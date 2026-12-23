"""One-factor-at-a-time sensitivity of the MLP vs. PIKAN comparison (infinite domain).

Starting from the baseline used in the manuscript (beta = 5, N_obs = 100, sigma = 5.5),
one factor is varied at a time:

* spatial frequency of the manufactured solution, beta in u = exp(-alpha r^2) cos(beta y);
* number of observations of u and k, N_obs (observation sparsity);
* standard deviation of the Gaussian sampling distribution, sigma.

The architectures are the optimized infinite-domain configurations of the manuscript.
Runs already present in the results CSV are skipped, so the script can be resumed.

Usage (from this directory):
    python run_sensitivity.py {MLP,KAN} [group ...] [--force]

where each optional group is one of beta, n_obs, sigma (default: all groups).
Use --force to rerun selected configurations already present in the results CSV.
"""

import os
import sys

import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../utils"))

from pinns_infinite import run_experiment_inf, set_seed  # noqa: E402


class Sine(nn.Module):
    def forward(self, x):
        return torch.sin(x)


SEED = 2
BASELINE = dict(beta=5.0, n_obs=100, sigma=5.5)
LEVELS = {
    "beta": [2.5, 5.0, 7.5, 10.0],
    "n_obs": [25, 50, 100, 200],
    "sigma": [2.5, 4.0, 5.5, 7.0, 10.0],
}

CONFIGS = {
    "KAN": dict(hidden_layers=3, hidden_units=15, grid_size=5, spline_order=4, adam_lr=1e-4),
    "MLP": dict(hidden_layers=3, hidden_units=90, activation=Sine(), adam_lr=1e-3),
}


def design(groups=None):
    runs = []
    for factor, values in LEVELS.items():
        if groups and factor not in groups:
            continue
        for value in values:
            run = dict(BASELINE, **{factor: value})
            if run not in runs:
                runs.append(run)
    return runs


def completed(results_dir):
    path = os.path.join(results_dir, "summary_metrics.csv")
    if not os.path.isfile(path):
        return set()
    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip()
    return {(float(r.pde_beta), int(r.n_obs_u), float(r.sigma)) for r in frame.itertuples()}


def main(model_type, results_dir, groups=None, force=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_default_dtype(torch.float32)
    done = completed(results_dir)
    for run in design(groups):
        if not force and (run["beta"], run["n_obs"], run["sigma"]) in done:
            continue
        print(f"[{model_type}] beta={run['beta']}, N_obs={run['n_obs']}, sigma={run['sigma']}", flush=True)
        set_seed(SEED)
        run_experiment_inf(
            model_type=model_type,
            sigma=run["sigma"],
            n_obs_u=run["n_obs"],
            n_obs_k=run["n_obs"],
            beta=run["beta"],
            seed=SEED,
            adam_iters=2000,
            lbfgs_iters=2000,
            eval_domain=(-10.0, 10.0, -10.0, 10.0),
            results_dir=results_dir,
            device=device,
            **CONFIGS[model_type],
        )


if __name__ == "__main__":
    model = sys.argv[1].upper()
    arguments = sys.argv[2:]
    force = "--force" in arguments
    selected = [arg for arg in arguments if arg != "--force"]
    unknown = set(selected) - set(LEVELS)
    if unknown:
        sys.exit(f"Unknown group(s): {sorted(unknown)}; choose from {list(LEVELS)}")
    main(model, f"results_{model.lower()}", selected or None, force=force)
