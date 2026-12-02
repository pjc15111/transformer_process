"""Ordered transformer workers with shared attention over their KV banks."""
import torch
from torch import nn
from torch.nn import functional as F


class Worker(nn.Module):
    def __init__(self, vocab, width, context):
        super().__init__()
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Embedding(context, width)
        self.norm = nn.LayerNorm(width)
        self.initial_state = nn.Parameter(torch.randn(width))
        self.query = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.output = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width),
                                nn.GELU(), nn.Linear(4 * width, width))
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, vocab))


class Workers(nn.Module):
    def __init__(self, vocab, width=256, heads=4, count=4, context=512):
        super().__init__()
        if width % heads or min(heads, count, context) < 1:
            raise ValueError("invalid head count, worker count or context")
        self.workers = nn.ModuleList(Worker(vocab, width, context) for _ in range(count))
        self.firing_order = (3, 2, 3, 2, 1, 3, 2, 1, 0) if count == 4 else tuple(reversed(range(count)))
        # At token start, number last round's firing slots -len(order)..-1.
        last = {worker: j - len(self.firing_order) for j, worker in enumerate(self.firing_order)}
        self.recent_lengths = []
        for j, worker in enumerate(self.firing_order, start=count):
            self.recent_lengths.append(j - last[worker] - 1)
            last[worker] = j
        self.heads = heads
        self.context = context

    def initial_states(self, batch):
        return torch.stack([w.initial_state for w in self.workers]).expand(batch, -1, -1)

    def step(self, token, pos, past, previous, mask=None, groups=1, previous_block=None):
        # token and pos: [batch]. Each past round contributes input and state
        # from every worker. Groups are independent replay windows.
        xs = [w.token(token) + w.position(pos) for w in self.workers]
        inputs = torch.stack([w.kv(w.norm(x)) for w, x in zip(self.workers, xs)], 1)
        packed = inputs.reshape(token.numel() // groups, groups * len(xs), -1)
        bank = torch.cat((past, packed), 1) if past is not None else packed
        batch = bank.size(0)
        # Each appended state has one entry per window in window order.
        same_window = torch.eye(groups, dtype=torch.bool, device=token.device) if mask is not None else None
        states = list(previous.unbind(1))
        state_kvs = []
        if previous_block is None and past is not None:
            previous_block = past[:, -(len(xs) + len(self.firing_order)):]
        recent = inputs if previous_block is None else torch.cat((previous_block, inputs), 1)
        current_slots = len(xs)
        for i, interval in zip(self.firing_order, self.recent_lengths):
            w = self.workers[i]
            query = w.query(w.norm(states[i]))
            # Keep each replay window local for the first read. Exclude the
            # worker's own last firing, even when it occurred one token ago.
            interval_bank = recent[:, -interval:]
            interval_keys, interval_values = [
                t.reshape(token.numel(), interval_bank.size(1), self.heads, -1).transpose(1, 2)
                for t in interval_bank.chunk(2, -1)
            ]
            q = query.reshape(token.numel(), self.heads, 1, -1)
            recent_mask = None
            if interval_bank.size(1) > current_slots:
                # The first token has no prior round; its replay prefix is padding.
                in_current = torch.arange(interval_bank.size(1), device=pos.device) >= interval_bank.size(1) - current_slots
                recent_mask = ((pos[:, None] > 0) | in_current)[:, None, None, :]
            summary = F.scaled_dot_product_attention(q, interval_keys, interval_values,
                                                     attn_mask=recent_mask)
            query = summary.reshape(batch, groups, self.heads, -1).transpose(1, 2)
            keys, values = [t.reshape(batch, bank.size(1), self.heads, -1).transpose(1, 2)
                            for t in bank.chunk(2, -1)]
            mixed = F.scaled_dot_product_attention(query, keys, values, attn_mask=mask)
            y = xs[i] + w.output(mixed.transpose(1, 2).reshape_as(xs[i]))
            y = y + w.ff(y)
            state_kv = w.kv(w.norm(y))
            states[i] = y
            state_kvs.append(state_kv)
            if i:
                recent = torch.cat((recent, state_kv[:, None]), 1)
                current_slots += 1
                bank = torch.cat((bank, state_kv.reshape(batch, groups, -1)), 1)
                if mask is not None:
                    mask = torch.cat((mask, same_window), 1)

        # Cache every firing, but carry only each worker's latest state forward.
        writes = torch.cat((inputs, torch.stack(state_kvs, 1)), 1)
        logits = [w.readout(y) for w, y in zip(self.workers, states)]
        return torch.stack(logits, 1), writes, torch.stack(states, 1)

    @torch.no_grad()
    def rollout(self, tokens, steps=None):
        """Teacher-force supplied prefix, then feed sampled global tokens back."""
        batch, prefix = tokens.shape
        length = prefix if steps is None else steps
        if not 1 <= prefix <= length <= self.context:
            raise ValueError("expected a nonempty prefix and length within context")
        past = None
        previous = self.initial_states(batch)
        emitted, writes, states = [], [], []
        writers = tokens.new_zeros((batch, length), dtype=torch.long)
        for i in range(length):
            x = tokens[:, i] if i < prefix else emitted[-1]
            logits, block, previous = self.step(x, torch.full_like(x, i), past, previous)
            states.append(previous)
            sample = logits[:, 0].softmax(-1).multinomial(1).squeeze(1)
            emitted.append(sample)
            writes.append(block)
            past = block if past is None else torch.cat((past, block), 1)
        return torch.stack(emitted, 1), writers, (torch.stack(writes, 1), torch.stack(states, 1))

    def force(self, tokens, writers, snapshot, horizon=3):
        """Replay all disjoint TBPTT windows in parallel, including a short tail."""
        batch, length = tokens.shape
        if horizon < 1:
            raise ValueError("horizon must be positive")
        horizon = min(horizon, length)
        starts = torch.arange(0, length, horizon, device=tokens.device)
        windows = starts.numel()
        kv, states = snapshot
        slots, features = kv.shape[-2:]
        # The first window learns its initial state. Later windows start from
        # the detached worker outputs immediately before their first position.
        previous = torch.cat((self.initial_states(batch)[:, None],
                              states.detach()[:, starts[1:] - 1]), dim=1).flatten(0, 1)
        previous_block = kv.detach()[:, (starts - 1).clamp_min(0)].flatten(0, 1)
        past = kv.detach()[:, :(windows - 1) * horizon].flatten(1, 2)
        # Each query sees its frozen prefix and only its own window's live writes.
        mask = torch.arange(past.size(1), device=tokens.device) < starts[:, None] * slots
        same_window = torch.eye(windows, dtype=torch.bool, device=tokens.device)
        input_mask = same_window.repeat_interleave(len(self.workers), dim=1)
        write_mask = same_window.repeat_interleave(slots, dim=1)
        outputs = []
        rows = torch.arange(batch * windows, device=tokens.device)
        for offset in range(horizon):
            pos = (starts + offset).clamp_max(length - 1)
            visible = torch.cat((mask, input_mask), 1)
            logits, block, previous = self.step(tokens[:, pos].reshape(-1), pos.repeat(batch),
                                                past, previous, visible, windows, previous_block)
            previous_block = block
            outputs.append(logits[rows, writers[:, pos].reshape(-1)].reshape(batch, windows, -1))
            past = torch.cat((past, block.reshape(batch, windows * slots, features)), 1)
            mask = torch.cat((mask, write_mask), 1)
        return torch.stack(outputs, 2).flatten(1, 2)[:, :length]


class CausalBlock(nn.Module):
    def __init__(self, width, heads, ff_width):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, ff_width),
                                nn.GELU(), nn.Linear(ff_width, width))

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(
            batch, length, 3, self.heads, width // self.heads
        ).permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.output(attended.transpose(1, 2).reshape_as(x))
        return x + self.ff(x)


class Transformer(nn.Module):
    def __init__(self, vocab, context, width=256, heads=4, depth=4):
        super().__init__()
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Embedding(context, width)
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, vocab))
        # Workers each own embeddings and a readout. Spend the corresponding
        # parameter difference on FFN units, each costing 2 * width + 1.
        shared_params = sum(p.numel() for layer in (self.token, self.position, self.readout)
                            for p in layer.parameters())
        extra_params = (depth - 1) * shared_params + depth * width  # worker initial states
        extra_units = round(extra_params / (2 * width + 1))
        each, remainder = divmod(extra_units, depth)
        self.blocks = nn.Sequential(*(CausalBlock(width, heads, 4 * width + each + (i < remainder))
                                      for i in range(depth)))

    def forward(self, tokens):
        positions = torch.arange(tokens.size(1), device=tokens.device)
        return self.readout(self.blocks(self.token(tokens) + self.position(positions)))
