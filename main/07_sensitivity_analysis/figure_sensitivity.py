"""Sensitivity of the MLP vs. PIKAN comparison to beta, N_obs and sigma.

Rows show examples of each variation, mean global MAE, and training time.

Usage (from this directory, after running run_sensitivity.py for MLP and KAN):
    python figure_sensitivity.py [output_dir]
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, NullFormatter

from run_sensitivity import BASELINE, LEVELS, SEED
from infinite import analytical_solution_inf, generate_dataset_inf

COLORS = {"MLP": "#999999", "KAN": "#6BAED6"}
EDGE = {"MLP": "#333333", "KAN": "#1F77B4"}
LABELS = {"MLP": "MLP", "KAN": "PIKAN"}
MARKERS = {"MLP": "s", "KAN": "o"}
SPINE = "#808080"
FACTORS = (
    ("beta", "pde_beta", r"Spatial frequency $\beta$"),
    ("n_obs", "n_obs_u", r"Number of observations $N_{\mathrm{obs}}$"),
    ("sigma", "sigma", r"Sampling standard deviation $\sigma$"),
)
KEYS = {"beta": "pde_beta", "n_obs": "n_obs_u", "sigma": "sigma"}


def load(model):
    frame = pd.read_csv(os.path.join(f"results_{model.lower()}", "summary_metrics.csv"))
    frame.columns = frame.columns.str.strip()
    return frame.drop_duplicates(["pde_beta", "n_obs_u", "sigma"], keep="last")


def factor_slice(frame, factor):
    mask = pd.Series(True, index=frame.index)
    for other, value in BASELINE.items():
        if other != factor:
            mask &= frame[KEYS[other]] == value
    return frame[mask & frame[KEYS[factor]].isin(LEVELS[factor])].sort_values(KEYS[factor])


def style(ax):
    ax.tick_params(which="both", labelsize=6, colors=SPINE, labelcolor="black", width=0.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(SPINE)
        ax.spines[spine].set_linewidth(0.5)


def plot_examples(fig, slot, factor, levels):
    symbols = {"beta": r"\beta", "n_obs": r"N_{\mathrm{obs}}", "sigma": r"\sigma"}
    panels = slot.subgridspec(1, 3, wspace=0.10)
    for j, value in enumerate((levels[0], BASELINE[factor], levels[-1])):
        ax = fig.add_subplot(panels[0, j])
        if factor == "beta":
            coordinates = np.linspace(-3, 3, 200)
            x, y = np.meshgrid(coordinates, coordinates)
            ax.imshow(analytical_solution_inf(x, y, 0.5, value), origin="lower",
                      extent=(-3, 3, -3, 3), cmap="RdBu_r", vmin=-1, vmax=1)
        else:
            config = dict(BASELINE, **{factor: value})
            observations, _, _, _, collocation, *_ = generate_dataset_inf(
                sampling="gaussian", sigma=config["sigma"], n_obs_u=config["n_obs"],
                n_obs_k=config["n_obs"], n_pde=1000, seed=SEED,
            )
            points = (observations if factor == "n_obs" else collocation).detach().numpy()
            ax.scatter(*points.T, s=2 if factor == "n_obs" else 0.6,
                       color=EDGE["MLP"], linewidths=0, alpha=0.65)
            ax.set(xlim=(-20, 20), ylim=(-20, 20), aspect="equal")
        ax.set_title(fr"${symbols[factor]}={value:g}$", fontsize=6, pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(SPINE)
            spine.set_linewidth(0.5)


def plot(output_dir="figures"):
    data = {model: load(model) for model in ("MLP", "KAN")}
    fig = plt.figure(figsize=(6.3, 3.65))
    grid = fig.add_gridspec(3, 3, left=0.09, right=0.99, bottom=0.14, top=0.91,
                            wspace=0.18, hspace=0.35, height_ratios=(0.64, 1, 1))
    row_axes = {}

    for j, (factor, column, x_label) in enumerate(FACTORS):
        series = {}
        for model, frame in data.items():
            sub = factor_slice(frame, factor).copy()
            sub["mae"] = (sub["err_u_global"] + sub["err_k_global"]) / 2
            series[model] = sub
        levels = [
            value for value in LEVELS[factor]
            if any(np.isfinite(sub.loc[sub[column] == value, "mae"]).any() for sub in series.values())
        ]
        if len(levels) < 2 or BASELINE[factor] not in levels:
            raise ValueError(f"{factor}: expected finite results for the baseline and a variation")
        plot_examples(fig, grid[0, j], factor, levels)

        mae_ax = fig.add_subplot(grid[1, j], sharey=row_axes.get("mae"))
        time_ax = fig.add_subplot(grid[2, j], sharex=mae_ax, sharey=row_axes.get("training_time_sec"))
        for ax, y_col, y_label in ((mae_ax, "mae", "MAE"),
                                   (time_ax, "training_time_sec", "Training (s)")):
            row_axes.setdefault(y_col, ax)
            for model, sub in series.items():
                sub = sub[sub[column].isin(levels)]
                sub = sub.assign(**{y_col: sub[y_col].where(np.isfinite(sub["mae"]))})
                ax.plot(sub[column], sub[y_col], color=COLORS[model], linewidth=1.0, marker=MARKERS[model],
                        markersize=3.5, markerfacecolor=COLORS[model], markeredgecolor=EDGE[model],
                        markeredgewidth=0.5, label=LABELS[model])
            ax.axvline(BASELINE[factor], color=SPINE, linestyle="--", linewidth=0.5)
            style(ax)
            if j == 0:
                ax.set_ylabel(y_label, fontsize=7)
            else:
                ax.tick_params(axis="y", labelleft=False)
        if factor == "n_obs":
            time_ax.set_xscale("log")
            time_ax.xaxis.set_minor_formatter(NullFormatter())
        time_ax.set_xticks(levels, labels=[f"{v:g}" for v in levels])
        time_ax.set_xlabel(x_label, fontsize=7)
        mae_ax.tick_params(axis="x", labelbottom=False)

    mae_ax = row_axes["mae"]
    mae_ax.set_yscale("log")
    mae_ax.yaxis.set_minor_formatter(NullFormatter())
    mae_ax.legend(fontsize=6, frameon=False, loc="best")
    time_ax = row_axes["training_time_sec"]
    time_ax.set_ylim(bottom=0)
    time_ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    os.makedirs(output_dir, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(os.path.join(output_dir, f"sensitivity_analysis.{ext}"), bbox_inches="tight")
    return fig


if __name__ == "__main__":
    plot(sys.argv[1] if len(sys.argv) > 1 else "figures")
