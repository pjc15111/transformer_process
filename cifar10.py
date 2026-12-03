"""Train a small residual CNN on the CIFAR-10 binary distribution."""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import tarfile
import time

import torch
from torch import nn
from torch.nn import functional as F

from dual_adams import DualAdams
from order_mixture import OrderMixture
from adams_search import AdamsSearch, leaf_losses
from adams_rollout import AdamsRollout
from distance_rollout import DistanceRollout
from path_turn import ScalarPathTurn
from path_alpha import PowerLawSolver
from vector_rollout import VectorMidpointSolver


CIFAR_BINARY_MD5 = 'c32a1d4ab5d03f1284b67883e8d87530'


def load_data(archive):
    with archive.open('rb') as stream:
        if hashlib.file_digest(stream, 'md5').hexdigest() != CIFAR_BINARY_MD5:
            raise ValueError('Expected the official CIFAR-10 binary archive')
    with tarfile.open(archive, 'r:gz') as tar:
        def read(name):
            data = tar.extractfile('cifar-10-batches-bin/' + name)
            with data:
                return torch.frombuffer(bytearray(data.read()), dtype=torch.uint8).reshape(10000, 3073)
        train = torch.cat([read(f'data_batch_{i}.bin') for i in range(1, 6)])
        test = read('test_batch.bin')
    def split(records):
        return records[:, 1:].reshape(-1, 3, 32, 32), records[:, 0].long()
    return split(train), split(test)


class ResidualBlock(nn.Module):
    def __init__(self, inputs, outputs, stride):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(outputs), nn.ReLU(),
            nn.Conv2d(outputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs))
        self.skip = nn.Identity() if stride == 1 and inputs == outputs else nn.Sequential(
            nn.Conv2d(inputs, outputs, 1, stride=stride, bias=False), nn.BatchNorm2d(outputs))

    def forward(self, x):
        return F.relu(self.main(x) + self.skip(x))


def classifier():
    return nn.Sequential(nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16),
                         nn.ReLU(), ResidualBlock(16, 16, 1), ResidualBlock(16, 32, 2),
                         ResidualBlock(32, 64, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Linear(64, 10)).to(memory_format=torch.channels_last)


def images(x):
    return x.contiguous(memory_format=torch.channels_last).float().div_(127.5).sub_(1.)


@torch.no_grad()
def evaluate(model, data, ids):
    model.eval()
    loss = correct = 0.
    for batch in ids.split(256):
        logits = model(images(data[0][batch]))
        labels = data[1][batch]
        loss += F.cross_entropy(logits, labels, reduction='sum').item()
        correct += (logits.argmax(1) == labels).sum().item()
    return loss / len(ids), correct / len(ids)


def train_case(train, test, method, rate, seed, epochs, batch_size, output, test_final=True, schedule="constant", substeps=4, model=None, bank=None, progress=None, fractional_order=1., learn_order=False, tolerance=.1, search_width=4, search_depth=3, probe_every=20, mixture_mode="learned", execution="leaf"):
    if model is None:
        torch.manual_seed(seed)
        model = classifier()
    params = list(model.parameters())
    sizes = [p.numel() for p in params]
    order = torch.Generator().manual_seed(seed+1)
    split = torch.randperm(len(train[1]), generator=torch.Generator().manual_seed(481))
    valid, training = split[:5000], split[5000:]
    if method == 'adam':
        opt = torch.optim.Adam(params, lr=rate)
    elif method in ('beam','order-mixture','dual-adams'):
        opt = (DualAdams(mixture_mode,seed,execution) if method=='dual-adams' else
               OrderMixture(mixture_mode) if method=='order-mixture' else
               AdamsSearch(search_width,search_depth,fractional_order))
        opt.factor = rate
        if probe_every < 0:
            raise ValueError('probe_every must be nonnegative')
        updates = 0
    elif method in ('ab','abm'):
        opt = AdamsRollout(method,fractional_order,learn_order,tolerance)
        opt.factor = rate
    elif method == 'distance':
        opt = DistanceRollout(bank, substeps)
        opt.factor = rate
    elif method == 'path-turn':
        opt = ScalarPathTurn()
        opt.factor = rate
    elif method == 'path-rk2':
        opt = VectorMidpointSolver(substeps)
        opt.factor = rate
    else:
        opt = PowerLawSolver('path', False, history_length=32)
        opt.alpha.fill_(.25)
        opt.factor = rate
    if method != 'adam':
        opt.alpha.data = opt.alpha.data.to(params[0].device)
    fields = 'method rate seed batch epoch train_loss train_accuracy val_loss val_accuracy seconds test_loss test_accuracy schedule effective_rate'.split()
    if method in ('path-rk2', 'distance'):
        fields.append('substeps')
    if method in ('ab','abm'):
        fields.extend(['initial_q','learn_order','tolerance',*opt.metrics()])
    if method == 'beam':
        fields.extend(['order','width','depth','probe_every',*opt.metrics()])
    if method in ('order-mixture','dual-adams'):
        fields.extend(['mixture_mode','probe_every',*opt.metrics()])
    if method == "dual-adams":
        fields.append("execution")
    if method == 'path-turn':
        fields.extend(opt.metrics())
    with output.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        start = time.monotonic()
        for epoch in range(1, epochs+1):
            effective_rate = rate
            if schedule == "decay":
                # Drop after half and three quarters of the training budget.
                if epoch > epochs // 2:
                    effective_rate *= .3
                if epoch > 3 * epochs // 4:
                    effective_rate *= .3
            if method == 'adam':
                opt.param_groups[0]['lr'] = effective_rate
            else:
                opt.factor = effective_rate
            model.train()
            losses = correct = 0.
            batches = training[torch.randperm(len(training), generator=order)].split(batch_size)
            for batch_no, ids in enumerate(batches, 1):
                model.zero_grad(set_to_none=True)
                logits = model(images(train[0][ids]))
                labels = train[1][ids]
                loss = F.cross_entropy(logits, labels)
                loss.backward()
                if method == 'adam':
                    opt.step()
                else:
                    grad = torch.cat([p.grad.reshape(-1) for p in params])
                    if method in ('beam','order-mixture','dual-adams'):
                        updates += 1
                        score = None
                        if probe_every and updates % probe_every == 0:
                            # A separate batch from the training split, shared by
                            # every finalist. No validation/test examples enter search.
                            if len(batches)<2:
                                raise ValueError('beam probes require at least two training batches')
                            probe = batches[(batch_no-1+len(batches)//2) % len(batches)]
                            px, py = images(train[0][probe]), train[1][probe]
                            def score(moves):
                                return leaf_losses(model,moves,px,py)
                        if method == 'order-mixture':
                            move = opt.propose(grad,score)
                        else:
                            move = opt.search(grad,loss.item(),score)
                    else:
                        move = opt.step(grad, loss.item())
                    with torch.no_grad():
                        for p, delta in zip(params, move.split(sizes)):
                            p.add_(delta.reshape_as(p))
                batch_loss = loss.item()
                hits = (logits.argmax(1) == labels).sum().item()
                losses += batch_loss*len(ids)
                correct += hits
                if progress:
                    progress(epoch, batch_no, len(batches), batch_loss, hits/len(ids), effective_rate)
            vl, va = evaluate(model, train, valid)
            if not math.isfinite(vl):
                raise FloatingPointError(f'Nonfinite validation loss at epoch {epoch}')
            row = dict(method=method, rate=rate, schedule=schedule, effective_rate=effective_rate, seed=seed, batch=batch_size, epoch=epoch,
                       train_loss=losses/len(training), train_accuracy=correct/len(training),
                       val_loss=vl, val_accuracy=va, seconds=time.monotonic()-start)
            if test_final and epoch == epochs:
                row['test_loss'], row['test_accuracy'] = evaluate(model, test, torch.arange(len(test[1])))
            if method in ('path-rk2', 'distance'):
                row['substeps'] = substeps
            if method in ('ab','abm'):
                row.update(initial_q=fractional_order,learn_order=learn_order,tolerance=tolerance,**opt.metrics())
            if method == 'beam':
                row.update(order=fractional_order,width=search_width,depth=search_depth,
                           probe_every=probe_every,**opt.metrics())
            if method in ('order-mixture','dual-adams'):
                row.update(mixture_mode=mixture_mode,probe_every=probe_every,**opt.metrics())
            if method == "dual-adams":
                row["execution"] = execution
            if method == 'path-turn':
                row.update(opt.metrics())
            writer.writerow(row)
            stream.flush()
            print(method, rate, seed, epoch, f'val_loss={vl:.4f} acc={va:.2%}', flush=True)
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--method', choices=('adam','path','path-rk2','path-turn'), required=True)
    parser.add_argument('--rate', type=float, help='Adam learning rate or path multiplier')
    parser.add_argument('--substeps', type=int, default=4, help='midpoint substeps for path-rk2')
    parser.add_argument('--schedule', choices=('constant','decay'), default='constant')
    parser.add_argument('--seed', type=int, default=8179)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    rate = args.rate if args.rate is not None else (.003 if args.method == 'adam' else 1.75)
    train_case(*load_data(args.data), args.method, rate, args.seed, args.epochs, args.batch_size, args.output, schedule=args.schedule, substeps=args.substeps)
