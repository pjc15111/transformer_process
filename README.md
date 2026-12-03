# Optimizer experiments on MNIST and CIFAR-10

The experiments compare Adam with optimizers that estimate curvature from
recent parameter updates. CIFAR-10 uses a residual CNN. MNIST uses a small
fully connected classifier.

## Local setup

Use Python 3.11 or newer and a CPU PyTorch installation. From the repository root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## MNIST coordinate-step experiment

Run `.venv/bin/python mnist.py` with a CPU PyTorch installation. By default
the script reads the four standard compressed MNIST IDX files from
`/tmp/mnist-idx`. Use `--data DIRECTORY` to select another location and
`--epochs N` for a longer comparison.

To download the dataset:

```sh
mkdir -p /tmp/mnist-idx
for split in train t10k; do
  for file in images-idx3-ubyte labels-idx1-ubyte; do
    curl -fL "https://storage.googleapis.com/cvdf-datasets/mnist/$split-$file.gz" \
      -o "/tmp/mnist-idx/$split-$file.gz"
  done
done
```

Plain SGD (learning rate 0.1), Adam, and a learned coordinate optimizer train the same 32-hidden-unit classifier
from identical initial weights on identical minibatches. The shared predictor
uses five steps of per-weight history and tensor summaries. It fits a local
cubic with positive quadratic curvature, selects a bounded step toward its
minimum, and learns online from next-batch loss and gradient prediction errors.
Each epoch ends with evaluation on the official MNIST test set.

## CIFAR-10 residual CNN

The CPU example uses PyTorch and Python 3.11 or newer. The model has three
two-convolution residual blocks with 16, 32, and 64 channels and a global
average pooling classifier. Inputs are scaled to [−1, 1]. A fixed split of
45,000 training and 5,000 validation examples keeps optimizer selection
separate from the official 10,000-example test set.

Download the official binary archive and run one comparison arm:

```sh
curl -fL https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz -o /tmp/cifar-10-binary.tar.gz
.venv/bin/python cifar10.py --data /tmp/cifar-10-binary.tar.gz --method path --output cifar-path.csv
```

Choose `--method adam` for Adam. The `--rate` argument sets the Adam learning
rate or the path multiplier. The path optimizer uses fixed α = 0.25, a
32-move history, and curvature floor 5. Each epoch writes losses, accuracies,
and cumulative wall time to the output CSV.

To reproduce the comparison, run
`.venv/bin/python cifar10_study.py --data /tmp/cifar-10-binary.tar.gz`.
It screens three constant rates per optimizer for ten epochs on a common
seed, then uses the lowest final validation loss to select one rate per
method for three matched seeds at 24 epochs. Each seed runs both a constant
rate and a schedule multiplying the rate by 0.3 after epochs 12 and 18.
Only these final comparisons evaluate the test set. Per-epoch logs are saved
in `results/cifar10/`. Run `python3 cifar10_report.py` to regenerate the
three-seed summary and validation plot from the completed logs.

Across three matched CIFAR-10 confirmation seeds, path with decay reached
79.45% mean test accuracy and Adam with decay reached 77.95%. At constant
rates, Adam reached 74.99% and path reached 72.83%.
See the [final metrics](results/cifar10/summary.csv) and
[validation curves](results/cifar10/validation.svg).

## Earlier results

The MNIST [measurements](results/mnist/) and [figures](results/mnist/figures/)
are kept together. Start with the [path-length vs. Adam batch-size
comparison](results/mnist/batch_comparison.csv) and its
[plot](results/mnist/figures/batch-comparison.svg).
Historical sweep scripts write to their working directory unless they accept
an explicit output argument. For example, from the repository root:

```sh
(cd results/mnist && ../../.venv/bin/python ../../batch_comparison.py)
```

The [coordinate-step writeup](docs/coordinate_steps.pdf) and
[register-language results](docs/register_results.md) are archived in `docs/`.

### Vector gradient rollout

The CIFAR-10 example accepts `--method path-rk2 --substeps 4`. This
experimental optimizer projects each stored move on the predicted downhill
direction and regresses the **full vector** of observed gradient changes
against that projection. Its component along the direction sets the travel
speed using curvature floor 5. Its transverse component turns the predicted
gradient. Explicit midpoint integration advances both displacement and
predicted gradient over a total integration interval equal to the scheduled
path multiplier. The classifier receives the summed displacement once.
The first update uses the scalar solver's curvature prior of 10. The history
contains only applied batch updates and observed gradient changes.

### One-GPU CIFAR-10 sweep on UConn HPC

Use a CUDA-enabled PyTorch environment on the cluster. Submit from the repository root.
The first job downloads the official binary archive into `data/` and verifies
its checksum. Subsequent jobs reuse it. The download needs outbound HTTPS
from the compute node. To use a pre-staged archive, pass `--data PATH`.

```sh
sbatch cifar_gpu.sbatch --streams 3
tail -F results/cifar-gpu-sweep/overall.log
```

Each of 128 runs has its own directory. Follow its `progress.log` for every
batch, including loss, accuracy and effective rate. Its live
`epochs-*.partial.csv` records training and validation metrics per epoch and
becomes `epochs.csv` on success. The overall log records starts, completions,
failures and a progress snapshot every 30 seconds while batches are finishing.
Slurm captures stdout and stderr in `cifar-sweep-JOBID.out` and `.err`.
Resubmitting to the same output directory skips finished cases and restarts
interrupted cases from epoch one, retaining earlier attempt logs.

The grid crosses two seeds, two batch sizes (128, 256), constant/decayed
rates, path multipliers 1.75/3, three gradient-history estimators (directional
secants, four ordinary distance windows, four normalized Caputo orders), and
one/four midpoint substeps. Scalar path and Adam controls cover the same
seeds, batches and schedules, with two rates per method. The sweep compares
validation metrics; it does not score the test split. The history banks use
32 observed intervals. Fractional and window features are equally weighted
and blended with the directional secant according to alignment with the
latest move. Midpoint runs split a common estimated arc-length budget.

### Expanded CPU sweep with fractional Adams forecasts

On the cluster, submit `sbatch --parsable cifar_cpu.sbatch` from the checkout
containing the cached `data/cifar-10-binary.tar.gz`. No GPU is requested.
The job uses the default CPU partition; pass `-p PARTITION` if your allocation
requires one. The 512-element array runs two separate two-thread workers per
element. Each worker has two randomized, reproducibly assigned cases.
At full occupancy this uses 2,048 CPUs. Each element has a two-hour limit.
Resubmission skips finalized cases and retries interrupted ones from epoch one.
To retry an individual element use `sbatch --array=INDEX cifar_cpu.sbatch`.

The grid has 768 scalar-path, Adam and midpoint comparisons and 1,280 Adams
runs. Every configuration uses the same four seeds, 24 epochs, and validation
split. Adams AB and ABM integrate the gradient with a finite-memory Caputo
model. Weights and loss use ordinary left or trapezoidal quadrature. The
reference distance for fractional units is one unit of parameter-vector L2
distance. Both methods use predictor/corrector gradient disagreement for
adaptive subdivision of the scalar solver's proposed travel budget. The
minimum nominal substep is one eighth of that batch's budget. The tolerance
is a target, and the CSV records how often an accepted substep exceeded it.
Synthetic history is discarded after applying the endpoint displacement.

Fixed fractional orders range from 0.125 to 1 in increments of 0.125. Two
online versions start at 0.25 and 0.75. They adjust a bounded order from
the next observed gradient error using a finite-difference derivative of
the quadrature coefficients, holding the prior forecast nodes and field
values fixed. The exponent 0.25 used to weight the secant fit is separate.
Gradient angle, gradient-norm RMSE, and loss RMSE compare consecutive
minibatches and therefore include sampling noise.

Each array element writes `cifar-cpu-JOBID_INDEX.out` and `.err`; each case
writes `results/cifar-cpu-expanded/CASE/progress.log` and `epochs.csv`.
Run `.venv-hpc/bin/python cifar_cpu_sweep.py --summary` to count finished
runs and write `summary.csv` for configurations with all four seeds.

### Parallel CPU beam search

Submit `sbatch cifar_beam.sbatch` to compare a three-level Adams beam at
widths 4 and 8, orders 0.5 and 1, and real leaf reranking every 20 updates
or disabled. The 24 array elements use 16 CPUs each. Sibling forecasts are
batched matrix operations; the CNN scores finalists with batched functional
forwards and independent BatchNorm buffers. Actions follow predicted downhill,
blend with the last real displacement, or maintain the initial ray. Stopping
early selects a shorter move. The straight and zero controls enter the final
choice. The selected leaf's whole displacement is applied once.
Scores for all finalists on a probe use the same separate training batch.
Reported probe regret is relative to the evaluated shortlist on that batch;
validation loss, accuracy, forward counts, and elapsed time are the external
comparison. Each completed case writes `results/cifar-adams-beam/CASE/epochs.csv`.

### Flat CIFAR order-mixture comparison

Submit `sbatch cifar_mixture.sbatch` for 12 CPU-only jobs (four seeds, three
evaluators: online simplex weights, fixed equal weights, and order one).
All evaluators score four prescribed candidate paths: straight or one turn,
at half or full budget. The proposal uses order one. Orders 0.25, 0.5, 0.75
and 1 forecast losses for the same paths. Every 20 updates all four endpoints
are evaluated on the same separate training batch. The chosen move and probe
regret use pre-update weights. Only the learned arm fits the paired loss
differences relative to the full straight move. Validation, regret, and
end-of-epoch weights are in `results/cifar-order-mixture/CASE/epochs.csv`.

### Counterfactual training for Adams directions

Submit `sbatch cifar_dual.sbatch` for a three-action, three-level exhaustive
search. Each level batches its siblings. The legal actions are the last
measured downhill direction, an Adams direction from the measured trajectory,
and an Adams direction that also uses branch-local predicted history and a
virtual midpoint. Each proposer mixes directions from orders 0.25, 0.5,
0.75, and 1. The value is a separate convex linear combination of eight
loss-change forecasts (two history banks times four orders).

Every 20 updates, sample two of the nine possible two-action continuations
uniformly without replacement. Evaluate both continuations after each first
action, plus the predicted best leaf if distinct. Use one training probe
batch for all six or seven endpoints. Each first direction receives weight
equal to its mean loss advantage over the worst first action in those
matched comparisons. Train both proposers to align with the advantage-weighted
target via normalized dot products. Train value weights on centered endpoint
losses. The search applies the leaf chosen before seeing the probe labels.
The four arms freeze both sets of weights, train directions only, train
value only, or train both, on four common seeds. Epoch CSVs under
`results/cifar-dual-adams/` contain the mixtures, probe regret over the
sampled set, root-action loss spread, and training/validation metrics.

### Replan after the first edge

Run `bash submit_first_step.sh` from the cluster checkout for the matched
first-edge multiplier sweep. It submits first-edge execution with and without
subtree reuse at initial multipliers 1.5, 2.25, 3, 4, 6, and 9. Each Slurm array
runs four seeds and four learning modes. Use `sbatch cifar_dual.sbatch --rate 3
--execution reuse` for just one array. Existing leaf runs use the default
`--execution leaf`.

The chosen depth-three leaf determines which first edge to apply. In reuse
mode the selected child's descendants keep their edge displacements and
original distances. At the new root the algorithm replays them using the
newly measured gradient, treats them as eligible moves, and generates fresh
children too. Branches under other root actions are discarded. A retained
route can therefore have a different total length from a freshly generated
route. Probes still use matched suffixes of the three fresh proposals plus
the selected leaf. Epoch logs report average newly proposed edge length,
applied displacement norm, replayed edges, and fraction selecting a cached
first edge. Non-leaf output directories include the execution mode.

### Scalar path with one turn

Submit `sbatch cifar_path_turn.sbatch`. The matched 24-epoch comparison
uses straight path and path-turn, four seeds, batch 128, multipliers 3 and 4,
and the same decay schedule. The array requests 32 CPUs per run and limits
concurrency to four. Each turned step uses the scalar budget and estimates
the downhill direction at half that distance from the transverse component of
one vector secant fit. Metrics are in `results/cifar-path-turn/CASE/epochs.csv`.
