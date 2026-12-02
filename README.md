# Transformer process

From the project root on the HPC login node, submit setup to a GPU compute node:

```bash
sbatch setup.sbatch
```

Setup loads `python/3.12`, creates `.venv-hpc`, and installs the PyTorch
2.6.0 CUDA 12.4 wheel. If the cluster lists a patch-specific module name,
set `PYTHON_MODULE` to that name before setup and use it in the job shell.
Setup reuses installed packages and checks a CUDA tensor operation. After setup
succeeds (see `slurm-<jobid>.out`), submit the training job:

```bash
sbatch train.sbatch
```

The job requests one GPU on `general-gpu` for one hour and writes its training
log to `slurm-<jobid>.out`. To override training defaults, pass arguments after
the script name, for example `sbatch train.sbatch --steps 500 --seed 2`.

On a local machine without environment modules, setup uses `.venv` and
honors `PYTHON` and `PIP_INDEX_URL`.

The starter configuration has four always-awake, independently parameterized,
single-layer workers (width 256, four heads). At each public token, all four
publish their input KVs before any reads. Each worker attends to those inputs
and all workers' prior input and completed-state KVs. Workers fire in the
fixed order 3 → 2 → 1 → 0. Each completed state is immediately visible to
subsequent workers at the same token position. Each worker forms its next query from its own previous
post-feed-forward hidden state, starting with a learned initial vector. Worker 0 always supplies
the categorical distribution for the next public token.

Training generates fresh register-language traces and teacher-forces the public
inputs. It records detached KVs and worker hidden states, then scores
the fixed public writer with cross-entropy in parallel disjoint three-round windows.
Gradients cross live state writes inside each window. Window boundaries truncate
them. Training logs report next-token loss and correct ASK answers per minibatch.
For free generation, call `model.rollout(prefix, steps=N)` where N includes
the prefix rounds and fits the configured context. Its first return value holds
the sampled next token at each round. After the supplied prefix, every worker
consumes the same sampled global token. Workers maintain distinct continuous
state histories. The initial experiment uses supervised training and a fixed
always-awake schedule.

## Conventional baseline

Submit `sbatch train.sbatch --model transformer` for the four-layer causal
decoder. It uses width 256, four heads, and full-sequence teacher forcing.
The feed-forward widths absorb the parameter budget used by the workers'
separate embeddings and readouts, matching total size to within 256 parameters
at each context length. Both models print their parameter counts. Use the same
seed, batch size, length, and step count to compare them on identical traces.

Pass `--eval-traces 256` to score the trained model on 256 fresh register traces.
Evaluation uses a separate generator seeded with the training seed plus one.
The final line reports mean next-token loss and the number of correct ASK
answers out of all scored answers. Both models see identical evaluation traces
for the same seed, length and evaluation count.
