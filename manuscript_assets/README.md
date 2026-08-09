# Manuscript assets

This directory collects the figures and supporting code used for the
manuscript. The files are grouped by purpose and prefixed with their figure
number.

## Figures

- `figures/figure_1_application2all_data.png`: manuscript Figure 1.
- `figures/figure_2_sparse_rq_results.png`: manuscript Figure 2.

## GPFA variants and experiments

- `gpfa_variants/figure_1_gpfa_variants.py`: Figure 1 variants and synthetic
  profiling CLI.
- `gpfa_variants/figure_2_hard_sparse_experiment.py`: hard-sparse experiment
  used for Figure 2.
- `gpfa_variants/figure_2_sparse_gpfa.py`: sparse GPFA implementation required
  by the Figure 2 experiment.

## Plotting

- `plotting/plot_figure_1.py`: plotting code for Figure 1.
- `plotting/plot_figure_2.py`: plotting code for Figure 2.

## Packaged results

- `results/figure_1_synthetic_results.json`: synthetic profiling measurements
  used in Figure 1.
- `results/figure_1_neural_results.json`: neural-data profiling measurements
  used in Figure 1.
- `results/figure_2_hard_sparse_results.json`: exact-versus-sparse benchmark
  measurements for inducing-point counts from 5 through 120.
- `results/figure_2_hard_sparse_rq_P160.json`: additional Figure 2 measurements
  for 160 inducing points.
- `results/figure_2_hard_sparse_rq_P320_uniform.json`: additional Figure 2
  measurements for the uniform sparse model with 320 inducing points.

These packaged measurements make both plotting workflows reproducible without
relying on files outside the Git repository. The synthetic Figure 1 and all
Figure 2 results can also be regenerated with the commands below. The neural
results are retained as the measurements used for the manuscript because the
underlying neural dataset is not distributed with this repository.

## Setup

Run the commands below from a local clone of the repository. Create a virtual
environment and install the project with its runtime dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e . matplotlib
```

The commands use `python3`; replace it with the Python executable for your
environment if necessary.

## Figure 1

### Run the synthetic profiling experiment

`gpfa_variants/figure_1_gpfa_variants.py` defines the two comparison
implementations used by the Figure 1 profiling experiment:

- `GPFALinalgInv`, which uses direct dense matrix inversion.
- `GPFAPersymInv`, which uses the block-persymmetric matrix solver.

The variants inherit from the package's `BlockInvGPFA` estimator. The module
also provides a command-line interface that generates the synthetic profiling
results directly from simulated data:

```bash
python3 -m manuscript_assets.gpfa_variants.figure_1_gpfa_variants
```

The complete benchmark runs eight repetitions for ten trial-length conditions
and can take considerable time. Use a reduced run to verify the workflow:

```bash
python3 -m manuscript_assets.gpfa_variants.figure_1_gpfa_variants \
  --runs 1 \
  --conditions 1 \
  --em-iters 3 \
  --output manuscript_assets/results/figure_1_smoke_test.json
```

Run the script with `--help` for all simulation and fitting options. Its
default output is
`manuscript_assets/results/figure_1_synthetic_results.json`.

### Plotting

The plotting script reads the two committed profiling-result files:

- `results/figure_1_synthetic_results.json`
- `results/figure_1_neural_results.json`

```bash
python3 -m manuscript_assets.plotting.plot_figure_1
```

The default command regenerates
`manuscript_assets/figures/figure_1_application2all_data.png`. Use
`--synthetic-results`, `--neural-results`, or `--output` to override any of
these repository-relative paths.

## Figure 2

### Running the hard-sparse experiment

The experiment uses the exact `BlockInvGPFA` implementation from the main
package and the committed `figure_2_sparse_gpfa.py` implementation in this
directory. Run it from the repository root:

```bash
python3 -m manuscript_assets.gpfa_variants.figure_2_hard_sparse_experiment \
  --latent-kernel rq
```

The defaults run 10 random draws, 20 EM iterations, inducing-point counts of
5, 10, 20, 40, 80, and 120, and both uniform and optimized sparse variants.
This can be computationally expensive. A smaller smoke test is:

```bash
python3 -m manuscript_assets.gpfa_variants.figure_2_hard_sparse_experiment \
  --num-draws 1 \
  --Ms 5 \
  --em-iters 3 \
  --latent-kernel rq \
  --output manuscript_assets/results/figure_2_smoke_test.json
```

Use the following command to see all available controls:

```bash
python3 -m manuscript_assets.gpfa_variants.figure_2_hard_sparse_experiment --help
```

### Plotting

The Figure 2 plotting script accepts one or more experiment-result JSON files:

```bash
python3 -m manuscript_assets.plotting.plot_figure_2
```

By default, the experiment writes
`manuscript_assets/results/figure_2_hard_sparse_results.json`, and the plotter
merges that file with the packaged 160- and 320-inducing-point result files,
then writes
`manuscript_assets/figures/figure_2_sparse_rq_results.png`. The `--input` and
`--output` options can override those repository-relative defaults.

The `--rows` option selects a comma-separated subset of the six panel rows.
For example, `--rows 1,3,4` plots fit time, E-step time, and held-out MSE. When
multiple files are supplied to `--input`, the plotting script merges their
inducing-point results before creating the figure.
