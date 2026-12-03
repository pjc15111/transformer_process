"""Run independent CIFAR-10 cases on concurrent streams of one CUDA device."""
import argparse
import csv
import fcntl
import hashlib
import shutil
import tempfile
import urllib.request
import math
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import torch

from cifar10 import CIFAR_BINARY_MD5, classifier, load_data, train_case


def cached_archive():
    archive = Path('data/cifar-10-binary.tar.gz')
    archive.parent.mkdir(exist_ok=True)
    with archive.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if archive.is_file():
            with archive.open('rb') as stream:
                if hashlib.file_digest(stream, 'md5').hexdigest() == CIFAR_BINARY_MD5:
                    print(f'Using verified {archive}', flush=True)
                    return archive
        print(f'Downloading CIFAR-10 to {archive}', flush=True)
        url = 'https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz'
        with tempfile.NamedTemporaryFile(dir=archive.parent, delete=False) as tmp:
            partial = Path(tmp.name)
            try:
                with urllib.request.urlopen(url, timeout=120) as response:
                    shutil.copyfileobj(response, tmp)
                tmp.flush()
                with partial.open('rb') as stream:
                    if hashlib.file_digest(stream, 'md5').hexdigest() != CIFAR_BINARY_MD5:
                        raise ValueError('CIFAR-10 download checksum mismatch')
                partial.replace(archive)
            finally:
                partial.unlink(missing_ok=True)
    return archive


def grid():
    for seed, schedule, batch in product((23711, 49003), ('constant','decay'), (128,256)):
        for rate in (1.75, 3.):
            yield ('path', 'none', 0, rate, batch, schedule, seed)
            for bank, depth in product(('secant','windows','caputo'), (1,4)):
                yield ('distance', bank, depth, rate, batch, schedule, seed)
        for lr in (.003,.006):
            yield ('adam','none',0,lr,batch,schedule,seed)


def run_sweep(args):
    cases = list(grid())
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    # A second submission must not overwrite active per-run outputs.
    with (root/'overall.log').open('a', buffering=1) as overall:
        fcntl.flock(overall, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock = threading.Lock()
        active = {}
        counts = dict(done=0, failed=0, batches=0)
        total = sum(args.epochs*math.ceil(45000/c[4]) for c in cases)
        def record(message):
            line = (f'{datetime.now(timezone.utc).isoformat(timespec="seconds")} {message} '
                    f'runs={counts["done"]}/{len(cases)} failed={counts["failed"]} '
                    f'active={len(active)} batches={counts["batches"]}/{total}')
            print(line, file=overall)
            print(line, flush=True)

        train, test = load_data(args.data)
        train, test = [tuple(t.cuda() for t in split) for split in (train,test)]
        # Shared image tensors are immutable and ready on every worker stream.
        torch.cuda.synchronize()
        state = {}
        for seed in {c[-1] for c in cases}:
            torch.manual_seed(seed)
            state[seed] = classifier().state_dict()
        streams = threading.local()
        last_report = time.monotonic()
        record(f'START streams={args.streams} gpu={torch.cuda.get_device_name()} epochs={args.epochs}')

        def execute(case):
            nonlocal last_report
            method, bank, depth, rate, batch, schedule, seed = case
            name = f'{method}-{bank}-d{depth}-r{rate}-b{batch}-{schedule}-s{seed}-e{args.epochs}'
            folder = root/name
            folder.mkdir(exist_ok=True)
            final = folder/'epochs.csv'
            steps = args.epochs*math.ceil(45000/batch)
            with lock:
                if final.exists():
                    with final.open() as f:
                        rows = list(csv.DictReader(f))
                    if len(rows)!=args.epochs or int(rows[-1]['epoch'])!=args.epochs:
                        raise ValueError(f'incomplete finalized result {final}')
                    counts['done'] += 1
                    counts['batches'] += steps
                    record(f'SKIP completed {name}')
                    return
                active[name] = 0
                record(f'BEGIN {name}')
            # Each attempt gets its own file; a preempted run restarts from epoch one.
            attempt = time.time_ns()
            partial = folder/f'epochs-{attempt}.partial.csv'
            with (folder/'progress.log').open('a', buffering=1) as log:
                print(f'START attempt={attempt} {name}', file=log)
                def progress(epoch, index, batches, loss, accuracy, effective_rate):
                    nonlocal last_report
                    print(f'epoch={epoch}/{args.epochs} batch={index}/{batches} loss={loss:.6g} '
                          f'acc={accuracy:.5f} rate={effective_rate:.6g}', file=log)
                    with lock:
                        counts['batches'] += 1
                        active[name] += 1
                        now = time.monotonic()
                        if now-last_report >= 30:
                            record('PROGRESS ' + ' '.join(f'{k}@{v}' for k,v in active.items()))
                            last_report = now
                try:
                    if not hasattr(streams,'current'):
                        streams.current = torch.cuda.Stream()
                    with torch.cuda.stream(streams.current):
                        model = classifier()
                        model.load_state_dict(state[seed])
                        model = model.cuda()
                        result = train_case(train,test,method,rate,seed,args.epochs,batch,partial,
                                            test_final=False,schedule=schedule,substeps=depth,
                                            model=model,bank=bank,progress=progress)
                        streams.current.synchronize()
                    partial.rename(final)
                    print(f'DONE val_loss={result["val_loss"]} val_accuracy={result["val_accuracy"]}', file=log)
                    with lock:
                        del active[name]
                        counts['done'] += 1
                        record(f'DONE {name} val_loss={result["val_loss"]:.5f}')
                except Exception:
                    traceback.print_exc(file=log)
                    with lock:
                        active.pop(name,None)
                        counts['failed'] += 1
                        record(f'FAILED {name}')
                    raise

        errors = []
        with ThreadPoolExecutor(args.streams) as pool:
            for future in as_completed([pool.submit(execute,c) for c in cases]):
                try:
                    future.result()
                except Exception as exc:
                    errors.append(str(exc))
        record('END')
        if errors:
            raise RuntimeError(f'{len(errors)} failed cases; first error: {errors[0]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, help='existing CIFAR-10 binary archive; otherwise download and cache it')
    parser.add_argument('--output', type=Path, default=Path('results/cifar-gpu-sweep'))
    parser.add_argument('--streams', type=int, default=3)
    parser.add_argument('--epochs', type=int, default=24)
    args = parser.parse_args()
    if min(args.streams, args.epochs)<1:
        parser.error('streams and epochs must be positive')
    if not torch.cuda.is_available():
        parser.error('CUDA-enabled PyTorch and one allocated GPU are required')
    torch.set_num_threads(1)
    if args.data is None:
        args.data = cached_archive()
    run_sweep(args)
