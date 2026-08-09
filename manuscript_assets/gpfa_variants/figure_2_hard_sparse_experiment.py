"""Benchmark exact and sparse GPFA on hard multi-timescale latent functions."""

import argparse
import json
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    ConstantKernel,
    RBF,
    RationalQuadratic,
    WhiteKernel,
)
from sklearn.linear_model import LinearRegression

from blockinvgpfa import BlockInvGPFA
from .figure_2_sparse_gpfa import SparseGPFA


CONDITIONS = {
    "Variable trial lengths": [650, 750, 850, 950, 1050, 1150, 1250, 1350],
    "Fixed trial lengths": [1000] * 8,
}
ASSET_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MS = [5, 10, 20, 40, 80, 120]
DEFAULT_SEEDS = [0, 10, 42, 100, 123, 256, 1024, 2024, 2718, 31415]
TRUE_LENGTH_SCALES = [0.5, 0.7, 0.9, 1.1]
TRUE_RQ_ALPHAS = [0.5, 0.75, 1.0, 1.5]
Z_DIM = len(TRUE_LENGTH_SCALES)
X_DIM = 50
BIN_SIZE_FULL = 0.025
BIN_SIZE_TRAIN = 2 * BIN_SIZE_FULL


def make_kernel(length_scale, kernel_family="rbf", alpha=1.0):
    if kernel_family == "rbf":
        base_kernel = RBF(length_scale=length_scale)
    elif kernel_family == "rq":
        base_kernel = RationalQuadratic(length_scale=length_scale, alpha=alpha)
    else:
        raise ValueError(f"Unknown kernel family: {kernel_family}")
    return (
        ConstantKernel(0.999, constant_value_bounds="fixed")
        * base_kernel
        + ConstantKernel(0.001, constant_value_bounds="fixed")
        * WhiteKernel(noise_level=1.0, noise_level_bounds="fixed")
    )


def initial_kernels(kernel_family="rbf"):
    return [make_kernel(0.3, kernel_family=kernel_family) for _ in range(Z_DIM)]


def generate_dataset(seed, lengths, kernel_family="rbf"):
    rng = np.random.default_rng(seed)
    C = rng.normal(0, 1, (X_DIM, Z_DIM))
    noise_std = rng.uniform(0.2, 0.5, X_DIM)
    X_train, Z_train, Z_test, t_train, t_test = [], [], [], [], []
    for trial_id, T in enumerate(lengths):
        times = np.arange(T) * BIN_SIZE_FULL
        latents = []
        for latent_id, scale in enumerate(TRUE_LENGTH_SCALES):
            gp = GaussianProcessRegressor(
                kernel=make_kernel(
                    scale,
                    kernel_family=kernel_family,
                    alpha=TRUE_RQ_ALPHAS[latent_id],
                )
            )
            draw_seed = seed + 1000 * trial_id + latent_id
            latents.append(
                gp.sample_y(times[:, None], random_state=draw_seed).ravel()
            )
        Z = np.asarray(latents)
        X = C @ Z + rng.normal(0, noise_std[:, None], (X_DIM, T))
        X_train.append(X[:, 0::2])
        Z_train.append(Z[:, 0::2])
        Z_test.append(Z[:, 1::2])
        t_train.append(times[0::2])
        t_test.append(times[1::2])
    return X_train, Z_train, Z_test, t_train, t_test


class LikelihoodFreeTimer:
    """Record exact inference calls made without log-likelihood evaluation."""

    def __init__(self):
        self.times = []

    def __call__(self, function):
        @wraps(function)
        def wrapper(*args, **kwargs):
            timed = kwargs.get("get_ll", True) is False
            start = perf_counter()
            result = function(*args, **kwargs)
            if timed:
                self.times.append(perf_counter() - start)
            return result

        return wrapper


@contextmanager
def timed_exact_e_steps(timer):
    original = BlockInvGPFA._infer_latents
    with patch.object(BlockInvGPFA, "_infer_latents", timer(original)):
        yield


def fit_alignment(estimated, truth):
    alignment = LinearRegression(fit_intercept=False)
    alignment.fit(np.hstack(estimated).T, np.hstack(truth).T)
    return alignment


def exact_predictions(model, latent_train, t_train, t_test):
    predictions = []
    for latent, train_times, test_times in zip(latent_train, t_train, t_test):
        prediction = np.empty((model.z_dim, len(test_times)))
        for latent_id, kernel in enumerate(model.gp_kernel):
            K_train = kernel(train_times[:, None]) + 1e-6 * np.eye(len(train_times))
            K_test_train = kernel(test_times[:, None], train_times[:, None])
            prediction[latent_id] = K_test_train @ np.linalg.solve(
                K_train, latent[latent_id]
            )
        predictions.append(prediction)
    return predictions


def aligned_mse(predictions, truth, alignment):
    values = []
    for prediction, target in zip(predictions, truth):
        aligned = alignment.predict(prediction.T).T
        values.append(np.mean((aligned - target) ** 2))
    return float(np.mean(values))


def fit_exact(data, kernel_family, em_iters, verbose):
    X, Z_train, Z_test, t_train, t_test = data
    model = BlockInvGPFA(
        bin_size=BIN_SIZE_TRAIN,
        gp_kernel=initial_kernels(kernel_family),
        z_dim=Z_DIM,
        em_max_iters=em_iters,
        em_tol=-np.inf,
        freq_ll=max(5, em_iters + 1),
        verbose=verbose,
    )
    timer = LikelihoodFreeTimer()
    fit_start = perf_counter()
    with timed_exact_e_steps(timer):
        model.fit(X)
    fit_time = perf_counter() - fit_start
    latent_train = [seq["Z_mu"] for seq in model.train_latent_seqs_]
    predictions = exact_predictions(model, latent_train, t_train, t_test)
    zero_inducing_times = [0.0] * len(timer.times)
    return {
        "fit_time": fit_time,
        "e_step_times": timer.times,
        "mean_e_step_time": float(np.mean(timer.times)),
        "inducing_optimization_times": zero_inducing_times,
        "mean_inducing_optimization_time": 0.0,
        "inducing_convergence_rate": 0.0,
        "mean_inducing_iterations": 0.0,
        "mean_inducing_function_evaluations": 0.0,
        "e_step_plus_inducing_times": timer.times,
        "mean_e_step_plus_inducing_time": float(np.mean(timer.times)),
        "effective_inference_times": timer.times,
        "mean_effective_inference_time": float(np.mean(timer.times)),
        "mse": aligned_mse(predictions, Z_test, fit_alignment(latent_train, Z_train)),
    }


def fit_sparse(
    data,
    M,
    optimized,
    kernel_family,
    em_iters,
    inducing_update_maxiter,
    inducing_update_maxfun,
    inducing_update_ftol,
    inducing_update_gtol,
    verbose,
):
    X, Z_train, Z_test, _, t_test = data
    model = SparseGPFA(
        num_inducing=M,
        optimize_inducing=optimized,
        inducing_update_maxiter=inducing_update_maxiter,
        inducing_update_maxfun=inducing_update_maxfun,
        inducing_update_ftol=inducing_update_ftol,
        inducing_update_gtol=inducing_update_gtol,
        gp_update_maxiter=1,
        bin_size=BIN_SIZE_TRAIN,
        gp_kernel=initial_kernels(kernel_family),
        z_dim=Z_DIM,
        em_max_iters=em_iters,
        em_tol=-np.inf,
        verbose=verbose,
    )
    fit_start = perf_counter()
    model.fit(X)
    fit_time = perf_counter() - fit_start
    latent_train = [seq["Z_mu"] for seq in model.train_latent_seqs_]
    predictions = model.predict_latent_means(X, t_test)
    inducing_times = model.fit_info_["inducing_optimization_time"]
    inducing_info = model.fit_info_["inducing_optimization_info"]
    e_step_times = model.fit_info_["e_step_time"]
    flat_inducing_info = [
        item
        for iteration_info in inducing_info
        for item in iteration_info
    ]
    convergence_rate = (
        float(np.mean([item["success"] for item in flat_inducing_info]))
        if flat_inducing_info
        else 0.0
    )
    mean_inducing_iterations = (
        float(np.mean([item["iterations"] for item in flat_inducing_info]))
        if flat_inducing_info
        else 0.0
    )
    mean_inducing_function_evaluations = (
        float(
            np.mean(
                [item["function_evaluations"] for item in flat_inducing_info]
            )
        )
        if flat_inducing_info
        else 0.0
    )
    effective_times = [
        e_step + inducing
        for e_step, inducing in zip(e_step_times, inducing_times)
    ]
    return {
        "fit_time": fit_time,
        "e_step_times": e_step_times,
        "mean_e_step_time": float(np.mean(e_step_times)),
        "inducing_optimization_times": inducing_times,
        "mean_inducing_optimization_time": float(np.mean(inducing_times)),
        "inducing_optimization_info": inducing_info,
        "inducing_convergence_rate": convergence_rate,
        "mean_inducing_iterations": mean_inducing_iterations,
        "mean_inducing_function_evaluations": (
            mean_inducing_function_evaluations
        ),
        "e_step_plus_inducing_times": effective_times,
        "mean_e_step_plus_inducing_time": float(np.mean(effective_times)),
        "effective_inference_times": effective_times,
        "mean_effective_inference_time": float(np.mean(effective_times)),
        "mse": aligned_mse(predictions, Z_test, fit_alignment(latent_train, Z_train)),
    }


def summarize(values):
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "sem": float(np.std(values, ddof=1) / np.sqrt(len(values)))
        if len(values) > 1
        else 0.0,
        "count": int(len(values)),
    }


def aggregate(raw):
    output = {}
    for condition, draws in raw.items():
        output[condition] = {}
        for method in draws[0]["methods"]:
            output[condition][method] = {}
            for metric in (
                "fit_time",
                "mean_e_step_time",
                "mean_inducing_optimization_time",
                "inducing_convergence_rate",
                "mean_inducing_iterations",
                "mean_inducing_function_evaluations",
                "mean_e_step_plus_inducing_time",
                "mean_effective_inference_time",
                "mse",
            ):
                output[condition][method][metric] = summarize(
                    [draw["methods"][method][metric] for draw in draws]
                )
    return output


def parse_ints(value):
    return [int(item) for item in value.split(",") if item.strip()]


def sparse_mode_flags(mode):
    if mode == "both":
        return (False, True)
    if mode == "uniform":
        return (False,)
    if mode == "optimized":
        return (True,)
    raise ValueError(f"Unknown sparse mode: {mode}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-draws", type=int, default=10)
    parser.add_argument("--Ms", type=parse_ints, default=DEFAULT_MS)
    parser.add_argument("--latent-kernel", choices=("rbf", "rq"), default="rbf")
    parser.add_argument("--em-iters", "--iterations", dest="em_iters", type=int, default=20)
    parser.add_argument(
        "--sparse-modes",
        choices=("both", "uniform", "optimized"),
        default="both",
        help="which sparse variants to run for each inducing-point count",
    )
    parser.add_argument("--inducing-update-maxiter", type=int, default=100)
    parser.add_argument("--inducing-update-maxfun", type=int, default=1000)
    parser.add_argument("--inducing-update-ftol", type=float, default=1e-7)
    parser.add_argument("--inducing-update-gtol", type=float, default=1e-5)
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=ASSET_ROOT / "results" / "figure_2_hard_sparse_results.json",
    )
    args = parser.parse_args()
    if args.em_iters < 3:
        raise ValueError("--em-iters must be at least 3 for likelihood-free exact timings")
    if args.inducing_update_maxiter < 1 or args.inducing_update_maxfun < 1:
        raise ValueError("Inducing optimizer limits must be positive.")
    if args.inducing_update_ftol < 0 or args.inducing_update_gtol < 0:
        raise ValueError("Inducing optimizer tolerances must be nonnegative.")
    seeds = DEFAULT_SEEDS[: args.num_draws]
    raw = {}
    for condition, lengths in CONDITIONS.items():
        print(f"\nEvaluating condition: {condition}")
        raw[condition] = []
        for seed in seeds:
            print(f"  draw seed={seed}")
            data = generate_dataset(seed, lengths, args.latent_kernel)
            methods = {
                "exact": fit_exact(
                    data,
                    args.latent_kernel,
                    args.em_iters,
                    args.verbose,
                )
            }
            exact = methods["exact"]
            print(
                f"    exact fit={exact['fit_time']:.2f}s "
                f"E-step={exact['mean_e_step_time']:.3f}s "
                f"MSE={exact['mse']:.5f}"
            )
            for M in args.Ms:
                for optimized in sparse_mode_flags(args.sparse_modes):
                    label = "optimized" if optimized else "uniform"
                    key = f"{label}_M{M}"
                    methods[key] = fit_sparse(
                        data,
                        M,
                        optimized,
                        args.latent_kernel,
                        args.em_iters,
                        args.inducing_update_maxiter,
                        args.inducing_update_maxfun,
                        args.inducing_update_ftol,
                        args.inducing_update_gtol,
                        args.verbose,
                    )
                    result = methods[key]
                    optimizer_summary = (
                        f"converged={result['inducing_convergence_rate']:.0%} "
                        f"opt-iters={result['mean_inducing_iterations']:.1f} "
                        if optimized
                        else ""
                    )
                    print(
                        f"    {label:9s} M={M:3d} fit={result['fit_time']:.2f}s "
                        f"E-step={result['mean_e_step_time']:.3f}s "
                        f"inducing-opt={result['mean_inducing_optimization_time']:.3f}s "
                        f"{optimizer_summary}"
                        f"E-step+inducing={result['mean_e_step_plus_inducing_time']:.3f}s "
                        f"MSE={result['mse']:.5f}"
                    )
            raw[condition].append({"seed": seed, "methods": methods})
    payload = {
        "config": {
            "conditions": CONDITIONS,
            "Ms": args.Ms,
            "sparse_modes": args.sparse_modes,
            "seeds": seeds,
            "em_iters": args.em_iters,
            "inducing_update_maxiter": args.inducing_update_maxiter,
            "inducing_update_maxfun": args.inducing_update_maxfun,
            "inducing_update_ftol": args.inducing_update_ftol,
            "inducing_update_gtol": args.inducing_update_gtol,
            "inducing_optimizer": (
                "L-BFGS-B; success requires SciPy convergence rather than "
                "termination at maxiter or maxfun"
            ),
            "latent_kernel": args.latent_kernel,
            "true_length_scales": TRUE_LENGTH_SCALES,
            "true_rq_alphas": TRUE_RQ_ALPHAS if args.latent_kernel == "rq" else None,
            "original_bin_size_seconds": BIN_SIZE_FULL,
            "training_grid_spacing_seconds": BIN_SIZE_TRAIN,
            "test_grid_spacing_seconds": BIN_SIZE_TRAIN,
            "test_grid_offset_seconds": BIN_SIZE_FULL,
            "split": (
                "even-indexed original bins are used for training and "
                "odd-indexed bins are held out for testing"
            ),
            "timing_average": (
                "mean over EM iterations within each ground-truth draw, then "
                "mean and SEM over ground-truth draws"
            ),
            "comparison_design": (
                "Each method is fit independently from the same training data. "
                "Sparse GPFA does not reuse parameters learned by exact GPFA."
            ),
            "primary_metrics": {
                "mean_e_step_time": (
                    "wall-clock execution time of the E-step, averaged over EM "
                    "iterations within each simulation run and then summarized "
                    "across simulation runs"
                ),
                "mse": (
                    "held-out aligned posterior-mean MSE against the true latent "
                    "functions at interleaved test time bins"
                ),
            },
            "inducing_location_objective": (
                "optimized sparse GPFA updates inducing locations using the "
                "data-dependent sparse variational GPFA ELBO, optimized with "
                "L-BFGS-B and analytic gradients; each trial has its own "
                "location vector, shared across latent dimensions within "
                "that trial"
            ),
            "e_step_plus_inducing_time": (
                "E-step plus inducing-location optimization in the same EM "
                "iteration; exact and uniform sparse have zero inducing cost"
            ),
            "effective_inference_time": (
                "backward-compatible alias for e_step_plus_inducing_time"
            ),
            "error_metric": "held-out aligned posterior-mean MSE against true latents",
        },
        "results": aggregate(raw),
        "raw_results": raw,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
