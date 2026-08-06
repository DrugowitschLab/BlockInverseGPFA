# ...
# Copyright 2021-2025 Brooks M. Musangu and Jan Drugowitsch.
# license Modified BSD, see LICENSE.txt for details.
# ...

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import sem

import matplotlib as mpl

# ─── Global Matplotlib style settings ────────────────────────────────────────
mpl.rcParams.update({
    # Font
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "font.size": 50,

    # Figure
    "figure.figsize": (6, 6),
    "figure.dpi": 100,
    "figure.autolayout": True,

    # Axes
    "axes.linewidth": 1,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.grid.which": "both",

    # Grid
    "grid.linestyle": "--",
    "grid.color": "0.8",
    "grid.alpha": 0.8,

    # Ticks
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 20,
    "ytick.major.size": 20,
    "xtick.labelsize": 35,
    "ytick.labelsize": 35,

    # Lines & markers
    "lines.linewidth": 5,
    "lines.markersize": 20,

    # Legend
    "legend.frameon": False,
    "legend.fontsize": 45,

    # Errorbar caps
    "errorbar.capsize": 20,
})

# ─── rename map ────────────────────────────────────────────────────────────────
RENAME = {
    "GPFA_Serial_BlockInv":   "BlockInv",
    "GPFA_Serial_PersymInv":  "PersymInv",
    "GPFA_Serial_LinalgInv":  "LinalgInv"
}

# ─── specify desired JSON key and display order ───────────────────────────────
MODEL_ORDER   = [
    "GPFA_Serial_BlockInv",
    "GPFA_Serial_PersymInv",
    "GPFA_Serial_LinalgInv",
]
DISPLAY_ORDER = [RENAME[k] for k in MODEL_ORDER]

# baseline keys
BASE_OLD = "GPFA_Serial_BlockInv"
BASE_NEW = RENAME[BASE_OLD]

# ─── color map for new names ─────────────────────────────────────────────────
model_colors = {
    "BlockInv":   "#4682B4",
    "PersymInv":  "green",
    "LinalgInv":  "#FF4500",
}

# ─── I/O ──────────────────────────────────────────────────────────────────────
def load_results(path):
    with open(path, "r") as f:
        return json.load(f)

# ─── generic extractor ────────────────────────────────────────────────────────
def extract_stats(results,
                  mode="infer",
                  base_old=None,
                  sem_ddof=1,
                  ratio_ddof=0):
    example = next(iter(results.values()))
    stats   = {RENAME.get(m, m): {} for m in example.keys()}

    for T_str, models in results.items():
        if T_str.startswith("[") and T_str.endswith("]"):
            lengths = [int(s) for s in T_str.strip("[]").split(",")]
            x = len(set(lengths))
        else:
            x = 1
        if mode == "ratio":
            t_base = np.array(models[base_old]["infer_latents_time"]).flatten()

        for old_name in MODEL_ORDER:
            data = models.get(old_name)
            if data is None:
                continue
            arr = np.array(data["infer_latents_time"]).flatten()
            mu, err = None, None
            if mode == "infer":
                mu  = arr.mean()
                err = sem(arr, ddof=sem_ddof)
            elif mode == "abs":
                mu = arr.mean()
                err = arr.std(ddof=ratio_ddof)
            elif mode == "ratio":
                ratios = (arr[:, None] / t_base[None, :]).ravel()
                mu  = ratios.mean()
                err = ratios.std(ddof=ratio_ddof)

            stats[RENAME[old_name]][x] = (mu, err)
    return stats

# ─── plotting functions ───────────────────────────────────────────────────────
def plot_infer(stats, outpath):
    """Plot mean +/- SEM bar chart for single_config raw runtimes."""
    xs = sorted({x for m in stats for x in stats[m]})
    for model in DISPLAY_ORDER:
        m_stats = stats[model]
        means   = [m_stats[x][0] for x in xs]
        errs    = [m_stats[x][1] for x in xs]
        plt.errorbar(xs, means, yerr=errs, fmt='-o',
                     color=model_colors[model], label=model)
    plt.xlabel(r'Number ($L$) of unique trial lengths')
    plt.ylabel("Avg. E-Step Runtime (s)")
    plt.xticks(xs)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    plt.savefig(outpath)
    plt.close()

def plot_ratio(stats, outpath):
    """Plot mean +/- SEM bar chart for single_config runtime ratios."""
    xs = sorted({x for m in stats for x in stats[m]})
    for model in DISPLAY_ORDER:
        m_stats = stats[model]
        means   = [m_stats[x][0] for x in xs]
        errs    = [m_stats[x][1] for x in xs]
        plt.errorbar(xs, means, yerr=errs, fmt='-o',
                     color=model_colors[model], label=model)
    plt.xlabel(r'Number ($L$) of unique trial lengths')
    plt.ylabel("E-Step Runtime Ratio")
    plt.xticks(xs)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    plt.savefig(outpath)
    plt.close()

# ─── single‐config bar‐chart plotters ───────────────────────────────────────────
def plot_infer_bar(stats, outpath):
    """Plot mean +/- SEM bar chart for single_config raw runtimes."""
    models = DISPLAY_ORDER
    means  = [stats[m][1][0] if 1 in stats[m] else stats[m][next(iter(stats[m]))][0] for m in models]
    errs   = [stats[m][1][1] if 1 in stats[m] else stats[m][next(iter(stats[m]))][1] for m in models]

    bars = plt.bar(models, means, width=0.4, yerr=errs,
                   color=[model_colors[m] for m in models])
    plt.xlabel('GPFA Model Vaniants')
    plt.ylabel('Avg. E-Step Runtime (s)')
    handles = list(bars)
    labels = models
    plt.legend(handles=handles, labels=labels, loc="upper left")
    plt.xticks([])
    plt.tight_layout()
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    plt.savefig(outpath)
    plt.close()


def plot_ratio_bar(stats, outpath):
    """Plot mean +/- STD bar chart for single_config runtime ratios."""
    models = DISPLAY_ORDER
    means  = [stats[m][1][0] if 1 in stats[m] else stats[m][next(iter(stats[m]))][0] for m in models]
    errs   = [stats[m][1][1] if 1 in stats[m] else stats[m][next(iter(stats[m]))][1] for m in models]
    bars = plt.bar(models, means, width=0.4, yerr=errs,
            color=[model_colors[m] for m in models])
    plt.xlabel('GPFA Model Vaniants')
    plt.ylabel('E-Step Runtime Ratio')
    hline = plt.axhline(y=1, color='black', linestyle='--', linewidth=1)
    handles = [hline] + list(bars)
    labels = ["GPFA_BlockInv baseline"] + models
    plt.legend(handles=handles, labels=labels, loc="upper left")
    plt.xticks([])
    # plt.tight_layout()
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    plt.savefig(outpath)
    plt.close()

def plot_synthetic_combined(stats_abs, stats_ratios, outpath):
    fig, axes = plt.subplots(1,2,figsize=(28,13), layout="constrained")
    xs = sorted({x for m in stats_abs for x in stats_abs[m]})

    # collect handles/labels for the left‐panel legend
    abs_handles = []
    abs_labels  = []

    # draw a single dashed baseline on the right—and also add it to the left legend
    hline = axes[1].axhline(
        1.0,
        color=model_colors[BASE_NEW],
        linestyle='--',
        linewidth=mpl.rcParams['lines.linewidth']
    )
    abs_handles.append(hline)
    abs_labels.append("Block-matrix baseline")

    for model in DISPLAY_ORDER:
        # absolute‐time curves
        m_abs = stats_abs[model]
        eb = axes[0].errorbar(
            xs,
            [m_abs[x][0] for x in xs],
            yerr=[m_abs[x][1] for x in xs],
            label=model,
            fmt='-o',
            color=model_colors[model]
        )
        abs_handles.append(eb)
        abs_labels.append(model)

        # ratio curves on the right, skipping baseline
        if model != BASE_NEW:
            m_rat = stats_ratios[model]
            axes[1].errorbar(
                xs,
                [m_rat[x][0] for x in xs],
                yerr=[m_rat[x][1] for x in xs],
                label=model,
                fmt='-o',
                color=model_colors[model]
            )

    # finalize left panel
    axes[0].set_xlabel("(a)")
    axes[0].set_ylabel('Avg. E-Step Runtime (s)')
    axes[0].grid(True)
    # axes[0].legend(abs_handles, abs_labels, loc='upper left')

    # finalize right panel
    axes[1].set_xlabel("(b)")
    axes[1].set_ylabel('Runtime Ratio (Arb. Units)')
    axes[1].grid(True)
    # axes[1].legend(abs_handles, abs_labels)

    fig.suptitle("Application to synthetic data")
    fig.supxlabel(r'Number of unique trial lengths ($L$)')
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    fig.savefig(outpath)
    plt.close()
    return abs_handles, abs_labels


def plot_neural_combined(stats_abs, stats_ratios, abs_handles, abs_labels, outpath):
    fig, axes = plt.subplots(1,2,figsize=(28,13), layout="constrained")
    models = DISPLAY_ORDER

    # Left: absolute-time bar chart
    means_abs = [stats_abs[m][1][0] for m in models]
    # errs_abs  = [stats_abs[m][1][1] for m in models]
    bars_rat = axes[0].bar(models, means_abs, width=0.6,
                color=[model_colors[m] for m in models])
    # axes[0].xaxis.set_label_coords(0.5, -0.05)
    axes[0].set_xlabel("(c)")
    axes[0].set_xticklabels([])
    axes[0].set_ylabel('Avg. E-Step Runtime (s)')
    axes[0].grid(axis='y', linestyle='--', alpha=0.7)

    # Right: ratio bar chart for all models
    # errs_r  = [0.0 if m == BASE_NEW else stats_ratios[m][1][1] for m in models]
    model_bars = [m for m in models if m != "BlockInv"]
    means_r = [stats_ratios[m][1][0] for m in models if m != "BlockInv"]
    axes[1].bar(model_bars, means_r, width=0.6,
                           color=[model_colors[m] for m in model_bars])
    # Baseline line
    hline = axes[1].axhline(y=1, color=model_colors["BlockInv"], linestyle='--',
                             linewidth=mpl.rcParams['lines.linewidth'])
    # axes[1].xaxis.set_label_coords(0.5, -0.05)
    axes[1].set_xlabel("(d)")
    axes[1].set_xticklabels([])
    axes[1].set_ylabel('Runtime Ratio (Arb. Units)')
    axes[1].grid(axis='y', linestyle='--', alpha=0.7)

    # Combined legend on right of second panel
    handles = [hline] + list(bars_rat)
    labels  = ["BlockInv baseline"] + models
    axes[1].legend(handles, labels, loc='center left', bbox_to_anchor=(1.05, 0.5))

    fig.suptitle("Application to real data", x=0.35)
    fig.supxlabel("GPFA Models", x=0.35)
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    fig.savefig(outpath)
    plt.close()

def plot_all_four_1x4(
    syn_stats_abs, syn_stats_ratios,
    neu_stats_abs, neu_stats_ratios,
    outpath
):
    # 1×4 layout, with panels (a),(b) equal width and (c) wider than (d)
    fig, axes = plt.subplots(
        1, 4,
        figsize=(56, 16),
        constrained_layout=True,
        gridspec_kw={
            'width_ratios': [1.2, 1.2, 1., .6],
            'wspace': 0.1
            },
    )
    ax_a, ax_b, ax_c, ax_d = axes

    # ─── (a) synthetic absolute‑time ─────────────────────────────────────────
    xs = sorted({x for m in syn_stats_abs for x in syn_stats_abs[m]})
    syn_handles = []
    syn_labels  = []

    # draw baseline on (b) and add to legend
    h = ax_b.axhline(1.0,
                     color=model_colors[BASE_NEW],
                     linestyle='--',
                     linewidth=plt.rcParams['lines.linewidth'])
    syn_handles.append(h)
    syn_labels.append("BlockInv baseline")

    for model in DISPLAY_ORDER:
        # (a)
        m_abs = syn_stats_abs[model]
        eb = ax_a.errorbar(
            xs,
            [m_abs[x][0] for x in xs],
            yerr=[m_abs[x][1] for x in xs],
            fmt='-o',
            label=model,
            color=model_colors[model]
        )
        syn_handles.append(eb)
        syn_labels.append(model)

        # (b)
        if model != BASE_NEW:
            m_rat = syn_stats_ratios[model]
            ax_b.errorbar(
                xs,
                [m_rat[x][0] for x in xs],
                yerr=[m_rat[x][1] for x in xs],
                fmt='-o',
                color=model_colors[model]
            )

    ax_a.set_xlabel("(a)", fontweight="bold")
    ax_a.set_ylabel("Avg. E-Step Runtime (s)")
    ax_a.grid(True)

    ax_b.set_xlabel("(b)", fontweight="bold")
    ax_b.set_ylabel("Runtime Ratio")
    ax_b.grid(True)
    ax_b.legend(syn_handles, syn_labels)

    # ─── (c) neural absolute‑time bar chart ─────────────────────────────────
    models = DISPLAY_ORDER
    means_abs = [neu_stats_abs[m][1][0] for m in models]
    ax_c.bar(models, means_abs, width=0.6,
             color=[model_colors[m] for m in models])
    ax_c.set_xlabel("(c)", fontweight="bold")
    ax_c.set_ylabel("Avg. E-Step Runtime (s)")
    ax_c.grid(axis='y', linestyle='--', alpha=0.7)

    # ─── (d) neural ratio bar chart ─────────────────────────────────────────
    neu_models = [m for m in models if m != "BlockInv"]
    means_r    = [neu_stats_ratios[m][1][0] for m in neu_models]
    ax_d.bar(neu_models, means_r, width=0.6,
             color=[model_colors[m] for m in neu_models])
    ax_d.axhline(1, color=model_colors["BlockInv"],
                 linestyle="--",
                 linewidth=plt.rcParams['lines.linewidth'])
    ax_d.set_xlabel("(d)", fontweight="bold")
    ax_d.set_ylabel("Runtime Ratio")
    ax_d.grid(axis='y', linestyle='--', alpha=0.7)

    y = 0.0

    fig.text(0.3, y,
            r'Number of unique trial lengths ($L$)',
            ha='center')
    fig.text(0.85, y,
            "GPFA Models",
            ha='center')


    # ─── finalize & save ────────────────────────────────────────────────────
    fig.suptitle("Application to synthetic (a,b) and neural (c,d) data")
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    fig.savefig(outpath)
    plt.close(fig)

# ─── main ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    src_synthetic_data = "../inverse_comparions.json"
    src_real_data = "../docs/inverse_comparison_neuro.json"

    infer_dst_syn = "synthetic_data/avg_infer_latents_runtime_comparison.png"
    ratio_dst_syn = "synthetic_data/avg_infer_latents_runtime_ratios.png"

    infer_dst_real = "real_data/avg_infer_latents_runtime_comparison.png"
    ratio_dst_real = "real_data/avg_infer_latents_runtime_ratios.png"

    results_syn = load_results(src_synthetic_data)
    results_real = load_results(src_real_data)

    infer_stats_syn = extract_stats(results_syn, mode="abs", sem_ddof=1)
    # plot_infer(infer_stats_syn, infer_dst_syn)

    infer_stats_real = extract_stats(results_real, mode="infer", sem_ddof=1)
    # plot_infer_bar(infer_stats_real, infer_dst_real)

    ratio_stats_syn = extract_stats(results_syn, mode="ratio", base_old=BASE_OLD, ratio_ddof=0)
    # plot_ratio(ratio_stats_syn, ratio_dst_syn)

    ratio_stats_real = extract_stats(results_real, mode="ratio", base_old=BASE_OLD, ratio_ddof=0)
    # plot_ratio_bar(ratio_stats_real, ratio_dst_real)

    # combined figures
    abs_handles, abs_labels = plot_synthetic_combined(
        infer_stats_syn, ratio_stats_syn,   "combined/application2synthetic_data.png"
        )
    plot_neural_combined(
        infer_stats_real, ratio_stats_real, abs_handles, abs_labels,
        "combined/application2neural_data.png"
        )
    # plot_all_four_1x4(
    #     infer_stats_syn, ratio_stats_syn,
    #     infer_stats_real, ratio_stats_real,
    #     "combined/application2all_data.png"
    # )
