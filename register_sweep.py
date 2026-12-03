"""Equal-time, equal-parameter SET/ASK pilot. Print one CSV row per condition."""
import argparse
import csv
import random
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

from model import Transformer, Workers
from train import predictions

WIDTH = 128
LENGTH = 96
NAMES = 'ABCDEFGHIJKLMNOP'
WORDS = ['START', 'SET', 'ASK', '=', ';', *NAMES, *map(str, range(16))]
IDS = {word: i for i, word in enumerate(WORDS)}
CONFIGS = [('workers', 16), ('transformer', 16), ('workers', 4), ('transformer', 4)]


def size(model):
    return sum(p.numel() for p in model.parameters())


class PartialBias(nn.Module):
    """Add learned biases to the first channels of a feed-forward projection."""
    def __init__(self, channels):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        return x + F.pad(self.bias, (0, x.size(-1) - self.bias.numel()))


def build(kind, depth, target):
    if kind == 'workers':
        model = Workers(len(WORDS), WIDTH, count=depth, context=LENGTH)
        blocks = model.workers
    else:
        model = Transformer(len(WORDS), LENGTH, WIDTH, depth=depth)
        blocks = model.blocks
    # Price the fixed parts, then divide the remaining budget between FFNs.
    fixed = size(model) - sum(size(b.ff[1]) + size(b.ff[3]) for b in blocks)
    budget = target - fixed - depth * WIDTH  # output biases
    units = (budget + 2 * WIDTH) // (2 * WIDTH + 1)
    biases = budget - units * 2 * WIDTH
    assert 0 <= biases <= units
    for i, block in enumerate(blocks):
        hidden = (units + depth - 1 - i) // depth
        biased = (biases + depth - 1 - i) // depth
        layers = [block.ff[0], nn.Linear(WIDTH, hidden, bias=biased == hidden)]
        if 0 < biased < hidden:
            layers.append(PartialBias(biased))
        block.ff = nn.Sequential(*layers, nn.GELU(), nn.Linear(hidden, WIDTH))
    assert size(model) == target
    return model


def batch(rng, registers, device):
    rows = []
    for _ in range(8):
        names = NAMES[:registers]
        values = {name: rng.randrange(16) for name in names}
        words = ['START']
        order = list(names)
        rng.shuffle(order)
        for name in order:
            words.extend(('SET', name, str(values[name]), ';'))
        # Guarantee at least one scored query, including at sixteen registers.
        first = True
        while len(words) <= LENGTH:
            name = rng.choice(names)
            if first or rng.random() < 0.5:
                words.extend(('ASK', name, '=', str(values[name]), ';'))
                first = False
            else:
                values[name] = rng.randrange(16)
                words.extend(('SET', name, str(values[name]), ';'))
        rows.append([IDS[w] for w in words[:LENGTH + 1]])
    data = torch.tensor(rows, device=device)
    return data[:, :-1], data[:, 1:]


def run(kind, depth, target, registers, args, deadline):
    start = time.monotonic()
    torch.manual_seed(1)
    model = build(kind, depth, target).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    rng = random.Random(1)
    steps = 0
    label = f'model={kind} depth_or_workers={depth} registers={registers}'
    print(f'start {label} budget_seconds={deadline - start:.1f}', file=sys.stderr, flush=True)
    # Time one held-out batch first so final evaluation fits in the slot.
    def evaluate(n):
        rng_eval = random.Random(9001)
        correct = total = 0
        with torch.no_grad():
            for _ in range(n):
                x, y = batch(rng_eval, registers, args.device)
                guess = predictions(model, x, 12).argmax(-1)
                mask = x == IDS['=']
                correct += ((guess == y) & mask).sum().item()
                total += mask.sum().item()
        return correct, total

    t = time.monotonic()
    evaluate(1)
    reserve = 1.5 * (time.monotonic() - t) * args.eval_batches
    longest = 0
    while steps == 0 or time.monotonic() + longest + reserve < deadline:
        t = time.monotonic()
        x, y = batch(rng, registers, args.device)
        logits = predictions(model, x, 12)
        ce = F.cross_entropy(logits.transpose(1, 2), y, reduction='none')
        weights = 1 + 15 * (x == IDS['='])
        loss = (ce * weights).sum() / weights.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        steps += 1
        with torch.no_grad():
            asks = x == IDS['=']
            correct = ((logits.argmax(-1) == y) & asks).sum().item()
            total = asks.sum().item()
        print(f'{label} step={steps} loss={loss.item():.4f} train_ASK={correct}/{total} '
              f'elapsed_seconds={time.monotonic() - start:.1f}', file=sys.stderr, flush=True)
        longest = max(longest, time.monotonic() - t)
        if args.steps and steps >= args.steps:
            break
    correct, total = evaluate(args.eval_batches)
    return [kind, depth, registers, target, steps, correct, total, round(correct / total, 5),
            round(time.monotonic() - start, 2)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--minutes', default=115, type=float)
    parser.add_argument('--steps', type=int, help='optional cap per condition')
    parser.add_argument('--registers', nargs='+', type=int, default=[1, 4, 16])
    parser.add_argument('--eval-batches', default=4, type=int)
    args = parser.parse_args()
    if (min(args.registers) < 1 or max(args.registers) > 16 or args.minutes <= 0
            or args.eval_batches < 1 or (args.steps is not None and args.steps < 1)):
        parser.error('invalid sweep bounds')
    target = size(Workers(len(WORDS), WIDTH, count=16, context=LENGTH))
    cases = [(k, d, n) for n in args.registers for k, d in CONFIGS]
    end = time.monotonic() + 60 * args.minutes
    writer = csv.writer(sys.stdout)
    writer.writerow(['model', 'depth_or_workers', 'registers', 'parameters', 'steps',
                     'correct', 'queries', 'accuracy', 'seconds'])
    for i, (kind, depth, registers) in enumerate(cases):
        now = time.monotonic()
        deadline = now + (end - now) / (len(cases) - i)
        writer.writerow(run(kind, depth, target, registers, args, deadline))
        sys.stdout.flush()


if __name__ == '__main__':
    main()
