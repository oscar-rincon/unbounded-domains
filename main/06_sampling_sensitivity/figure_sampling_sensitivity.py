"""Global MAE of u and k versus the width of the sampling distribution.

Usage (from this directory, after running run_sampling_sensitivity.py):
    python figure_sampling_sensitivity.py [output_dir]
"""

import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

PALETTE = {"MLP": "#333333", "KAN": "#1F77B4", "spine": "#808080", "ref": "#A6A6A6"}
MARKERS = {"MLP": "s", "KAN": "o"}
SELECTED = {"inf": 5.5, "semi": 7.0}
LENGTH_SCALE = 1.0  # decay length of u, 1/sqrt(2*alpha)


def load(domain, model):
    path = os.path.join(f"results_sensitivity_{domain}_{model.lower()}", "summary_metrics.csv")
    if not os.path.isfile(path):
        return None
    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip()
    key = "sigma" if domain == "inf" else "exp_scale"
    return frame.sort_values(key).drop_duplicates(key, keep="last").assign(width=lambda f: f[key])


def plot(output_dir="figures"):
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.0), sharex="col")
    fig.subplots_adjust(left=0.1, right=0.99, bottom=0.11, top=0.94, wspace=0.25, hspace=0.12)

    columns = (
        ("inf", r"Standard deviation $\sigma$", "Infinite domain"),
        ("semi", r"Mean sampling depth $1/\gamma$", "Semi-infinite domain"),
    )
    rows = (("err_u_global", r"MAE of $u$"), ("err_k_global", r"MAE of $k$"))

    for j, (domain, x_label, title) in enumerate(columns):
        for i, (err_col, y_label) in enumerate(rows):
            ax = axes[i, j]
            for model in ("MLP", "KAN"):
                frame = load(domain, model)
                if frame is None:
                    continue
                ax.plot(frame["width"], frame[err_col], color=PALETTE[model], marker=MARKERS[model],
                        markersize=3.5, linewidth=0.9, label=model)
            ax.axvline(SELECTED[domain], color=PALETTE["ref"], linestyle="--", linewidth=0.7,
                       label="Value used")
            ax.axvline(LENGTH_SCALE, color=PALETTE["ref"], linestyle=":", linewidth=0.7,
                       label=r"Decay length of $u$")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.tick_params(labelsize=6, colors=PALETTE["spine"], labelcolor="black")
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            for spine in ("left", "bottom"):
                ax.spines[spine].set_color(PALETTE["spine"])
            if j == 0:
                ax.set_ylabel(y_label, fontsize=7)
            if i == 0:
                ax.set_title(title, fontsize=7)
            else:
                ax.set_xlabel(x_label, fontsize=7)
                ax.set_xticks([1, 2, 4, 7, 10, 15] if domain == "semi" else [1, 2.5, 5.5, 10, 15])
                ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
                ax.minorticks_off()

    axes[0, 0].legend(fontsize=6, frameon=False, loc="upper right")
    os.makedirs(output_dir, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(os.path.join(output_dir, f"sampling_sensitivity.{ext}"), bbox_inches="tight")
    return fig


if __name__ == "__main__":
    plot(sys.argv[1] if len(sys.argv) > 1 else "figures")
