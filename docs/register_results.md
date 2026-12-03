# Register-language CPU experiments

The two models used the same sequence of training traces (seed 1), batch size 8,
64 next-token targets per trace, and AdamW with learning rate 0.0003. Each
evaluation used 128 fresh, teacher-forced traces (seed 9001), scored only on
the next token after `=`. The same evaluation set was reused across checkpoints.
Accuracy here measures the effects of these settings in a single training seed.

The four workers fire in order 3 → 2 → 1 → 0 and query their own last hidden
outputs. The default gradient window spans three public-token positions.
The conventional model is the parameter-matched four-layer causal decoder.
A weight of 16 multiplies the ordinary next-token loss on ASK answer positions
by 16 before dividing the batch loss by the sum of token weights.

## Held-out ASK accuracy after 256 steps

| Task | ASK loss weight | Workers | Conventional |
|---|---:|---:|---:|
| One register, SET and ASK | 16 | 302/846 (35.7%) | 846/846 (100%) |
| Four registers, SET and ASK | 1 | 41/673 (6.1%) | 139/673 (20.7%) |
| Four registers, SET and ASK | 16 | 43/673 (6.4%) | 145/673 (21.5%) |
| Full language | 1 | 13/345 (3.8%) | 24/345 (7.0%) |
| Full language | 16 | 15/345 (4.3%) | 59/345 (17.1%) |

Uniform guesses among the 16 valid values average 6.25%. On these exact
four-register retrieval and full-language evaluation sets, copying the most
recent number scored 187/673 (27.8%) and 85/345 (24.6%) respectively.
Remembering only the most recent SET for the queried register scored 193/345
(55.9%) on the full language. The full language also contains ADD modulo 16
and SWAP between two registers.

## Reproducing a condition

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python register_experiment.py \
    --model workers --task retrieval --answer-weight 16 --steps 1024
```

Use `--model transformer` for the conventional baseline. The task options are
`single`, `retrieval`, and `full`. The short four-register runs used eight CPU
threads. The longer runs and single-register control used four. Some jobs
overlapped, so their elapsed times are unsuitable for speed comparisons.
