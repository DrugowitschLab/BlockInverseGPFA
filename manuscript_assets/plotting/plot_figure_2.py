"""Plot reviewer-facing exact-versus-sparse GPFA benchmark results."""

import argparse
import copy
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

ASSET_ROOT = Path(__file__).resolve().parents[1]


SPARSE_METHODS = (
    ("uniform", "#3973ac", "o", "Uniform sparse GPFA"),
    ("optimized", "#7570b3", "s", "Optimized sparse GPFA"),
)

METRIC_ROWS = (
    ("fit_time", "Total fit time (s)"),
    (
        "mean_e_step_plus_inducing_time",
        "Mean E-step + inducing update time (s)",
    ),
    ("mean_e_step_time", "Mean E-step time (s)"),
    ("mse", "Held-out posterior-mean MSE"),
)


def parse_rows(value):
    rows = [int(item) for item in value.split(",") if item.strip()]
    if not rows or any(row < 1 or row > 6 for row in rows):
        raise argparse.ArgumentTypeError("rows must be selected from 1 through 6")
    if len(rows) != len(set(rows)):
        raise argparse.ArgumentTypeError("rows must not contain duplicates")
    return rows


def metric_arrays(results, method_prefix, Ms, metric):
    available_Ms = [M for M in Ms if f"{method_prefix}_M{M}" in results]
    means = np.asarray(
        [results[f"{method_prefix}_M{M}"][metric]["mean"] for M in available_Ms],
        dtype=float,
    )
    sems = np.asarray(
        [results[f"{method_prefix}_M{M}"][metric]["sem"] for M in available_Ms],
        dtype=float,
    )
    return np.asarray(available_Ms), means, sems


def merge_payloads(payloads):
    if len(payloads) == 1:
        return payloads[0]
    merged = copy.deepcopy(payloads[0])
    all_Ms = set(merged["config"]["Ms"])
    for payload in payloads[1:]:
        all_Ms.update(payload["config"]["Ms"])
        for condition, results in payload["results"].items():
            merged_results = merged["results"].setdefault(condition, {})
            for method, metrics in results.items():
                if method == "exact" and method in merged_results:
                    continue
                merged_results[method] = metrics
    merged["config"]["Ms"] = sorted(all_Ms)
    return merged


def exact_metric(results, metric):
    summary = results["exact"][metric]
    return summary["mean"], summary["sem"]


def positive(values):
    return np.maximum(values, 1e-12)


def plot_vs_m(ax, results, Ms, metric, ylabel):
    exact_mean, _ = exact_metric(results, metric)
    ax.axhline(
        max(exact_mean, 1e-12),
        color="#222222",
        linestyle="--",
        label="Exact BlockInvGPFA",
    )
    for prefix, color, marker, label in SPARSE_METHODS:
        method_Ms, means, sems = metric_arrays(results, prefix, Ms, metric)
        if len(method_Ms) == 0:
            continue
        ax.errorbar(
            method_Ms,
            positive(means),
            yerr=sems,
            color=color,
            marker=marker,
            capsize=3,
            label=label,
        )
    ax.set_ylabel(ylabel)
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xlim(min(Ms) * 0.8, max(Ms) * 1.25)
    ax.xaxis.set_major_locator(mticker.FixedLocator(Ms))
    ax.xaxis.set_major_formatter(mticker.FixedFormatter([str(M) for M in Ms]))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlabel("Number of inducing points (P)")
    ax.grid(alpha=0.25, which="both")


def plot_budget_tradeoff(ax, results, Ms, time_metric, xlabel):
    exact_time, exact_time_sem = exact_metric(results, time_metric)
    exact_mse, exact_mse_sem = exact_metric(results, "mse")
    ax.errorbar(
        max(exact_time, 1e-12),
        max(exact_mse, 1e-12),
        xerr=exact_time_sem,
        yerr=exact_mse_sem,
        color="#222222",
        marker="x",
        markersize=8,
        capsize=3,
        linestyle="none",
        label="Exact BlockInvGPFA",
    )
    for prefix, color, marker, label in SPARSE_METHODS:
        method_Ms, times, time_sems = metric_arrays(results, prefix, Ms, time_metric)
        _, mses, mse_sems = metric_arrays(results, prefix, Ms, "mse")
        if len(method_Ms) == 0:
            continue
        ax.errorbar(
            positive(times),
            positive(mses),
            xerr=time_sems,
            yerr=mse_sems,
            color=color,
            marker=marker,
            capsize=3,
            label=label,
        )
        for M, time_value, mse_value in zip(method_Ms, times, mses):
            ax.annotate(
                str(M),
                (max(time_value, 1e-12), max(mse_value, 1e-12)),
                color=color,
                fontsize=10,
                xytext=(4, 3),
                textcoords="offset points",
            )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Held-out posterior-mean MSE")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(alpha=0.25, which="both")


def add_panel_label(ax, label):
    ax.text(
        -0.07,
        1.2,
        label,
        transform=ax.transAxes,
        fontsize=16,
        fontweight="bold",
        va="top",
        ha="left",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        default=[
            ASSET_ROOT / "results" / "figure_2_hard_sparse_results.json",
            ASSET_ROOT / "results" / "figure_2_hard_sparse_rq_P160.json",
            ASSET_ROOT
            / "results"
            / "figure_2_hard_sparse_rq_P320_uniform.json",
        ],
        help="one or more result JSON files; multiple files are merged by P",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ASSET_ROOT / "figures" / "figure_2_sparse_rq_results.png",
    )
    parser.add_argument(
        "--rows",
        type=parse_rows,
        default=[1, 2, 3, 4, 5, 6],
        help=(
            "comma-separated panel rows: 1=fit time, 2=E-step plus inducing "
            "time, 3=E-step time, 4=MSE, 5=MSE versus E-step time, "
            "6=MSE versus E-step plus inducing time"
        ),
    )
    args = parser.parse_args()

    data = merge_payloads(
        [json.loads(input_path.read_text(encoding="utf-8")) for input_path in args.input]
    )
    Ms = np.asarray(data["config"]["Ms"])
    conditions = list(data["results"])

    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.labelsize": 14,
            "axes.titlesize": 16,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 13,
            "figure.titlesize": 17,
        }
    )
    n_rows = len(args.rows)
    figure, axes = plt.subplots(
        n_rows,
        len(conditions),
        figsize=(6.5 * len(conditions), 3.7 * n_rows + 1.5),
        squeeze=False,
    )

    for column, condition in enumerate(conditions):
        results = data["results"][condition]
        for output_row, selected_row in enumerate(args.rows):
            ax = axes[output_row, column]
            if selected_row <= len(METRIC_ROWS):
                metric, ylabel = METRIC_ROWS[selected_row - 1]
                plot_vs_m(ax, results, Ms, metric, ylabel)
            elif selected_row == 5:
                plot_budget_tradeoff(
                    ax,
                    results,
                    Ms,
                    "mean_e_step_time",
                    "Mean E-step time (s)",
                )
            else:
                plot_budget_tradeoff(
                    ax,
                    results,
                    Ms,
                    "mean_e_step_plus_inducing_time",
                    "Mean E-step + inducing update time (s)",
                )
            add_panel_label(
                ax,
                f"({chr(ord('a') + output_row * len(conditions) + column)})",
            )
        axes[0, column].set_title(condition)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=3,
        frameon=False,
    )
    figure.suptitle("Exact BlockInvGPFA and Sparse GPFA: Computation and Latent Generalization", y=0.94)
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(f"Plot saved to {args.output}")


if __name__ == "__main__":
    main()
