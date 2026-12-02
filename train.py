import argparse
import random

import torch
from torch.nn import functional as F

from model import Transformer, Workers


VOCAB = ['START', 'SET', 'ADD', 'SWAP', 'ASK', '=', ';', *'ABCD', *map(str, range(16))]
IDS = {word: i for i, word in enumerate(VOCAB)}


def trace(length, rng):
    values = {r: rng.randrange(16) for r in 'ABCD'}
    words = ['START']
    for r, v in values.items():
        words.extend(('SET', r, str(v), ';'))
    while len(words) < length:
        op = rng.choice(('SET', 'ADD', 'SWAP', 'ASK'))
        r = rng.choice('ABCD')
        if op == 'ASK':
            words.extend((op, r, '=', str(values[r]), ';'))
        elif op == 'SWAP':
            other = rng.choice([s for s in values if s != r])
            values[r], values[other] = values[other], values[r]
            words.extend((op, r, other, ';'))
        else:
            n = rng.randrange(16)
            values[r] = n if op == 'SET' else (values[r] + n) % 16
            words.extend((op, r, str(n), ';'))
    return [IDS[w] for w in words[:length]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=('workers', 'transformer'), default='workers')
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--length', type=int, default=128)
    parser.add_argument('--batch', type=int, default=2)
    parser.add_argument('--horizon', type=int, default=3)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if min(args.steps, args.length, args.batch, args.horizon) < 1:
        parser.error('steps, length, batch and horizon must be positive')
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    architecture = Workers if args.model == 'workers' else Transformer
    model = architecture(len(VOCAB), context=args.length).to(args.device)
    print(f'model={args.model} parameters={sum(p.numel() for p in model.parameters())}', flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for step in range(args.steps):
        data = torch.tensor([trace(args.length + 1, rng) for _ in range(args.batch)],
                            device=args.device)
        x, target = data[:, :-1], data[:, 1:]
        if args.model == 'workers':
            _, writers, snapshot = model.rollout(x)
            logits = model.force(x, writers, snapshot, args.horizon)
        else:
            logits = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        asks = x == IDS['=']
        correct = ((logits.argmax(-1) == target) & asks).sum().item()
        print(f'step={step+1} loss={loss.item():.4f} train_answers={correct}/{asks.sum().item()}',
              flush=True)


if __name__ == '__main__':
    main()
