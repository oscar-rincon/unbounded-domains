"""Sensitivity of the reconstruction error to the sampling-distribution parameters.

Infinite domain: Gaussian sampling with standard deviation sigma (both directions).
Semi-infinite domain: Gaussian sampling in x (sigma = 5.5) and exponential sampling
in depth with mean depth 1/gamma (numpy ``exp_scale``).

The architectures and training settings are those of the checkpoints used for the
sampling-strategy figures (main/03_individual_prediction/results) for the KANs and
those of the optimized MLPs (main/02_hyperparameter_tunning).

Usage (from this directory):
    python run_sampling_sensitivity.py {inf,semi} {MLP,KAN} [results_dir]
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../utils"))

from pinns_infinite import run_experiment_inf, set_seed  # noqa: E402
from pinns_semi_infinite import run_experiment_semi_inf  # noqa: E402


class Sine(nn.Module):
    def forward(self, x):
        return torch.sin(x)


SEED = 2
SIGMA_VALUES = [1.0, 2.5, 4.0, 5.5, 7.0, 10.0, 15.0]
MEAN_DEPTH_VALUES = [1.0, 2.0, 4.0, 7.0, 10.0, 15.0]
SIGMA_SEMI = 5.5

CONFIGS = {
    ("inf", "KAN"): dict(hidden_layers=3, hidden_units=15, grid_size=5, spline_order=4, adam_lr=1e-4),
    ("inf", "MLP"): dict(hidden_layers=3, hidden_units=90, activation=Sine(), adam_lr=1e-3),
    ("semi", "KAN"): dict(hidden_layers=3, hidden_units=25, grid_size=5, spline_order=3, adam_lr=1e-3),
    ("semi", "MLP"): dict(hidden_layers=2, hidden_units=104, activation=nn.Sigmoid(), adam_lr=1e-3),
}


def main(domain, model_type, results_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_default_dtype(torch.float32)
    config = CONFIGS[(domain, model_type)]

    if domain == "inf":
        for sigma in SIGMA_VALUES:
            set_seed(SEED)
            run_experiment_inf(
                model_type=model_type,
                sigma=sigma,
                seed=SEED,
                adam_iters=2000,
                lbfgs_iters=2000,
                eval_domain=(-10.0, 10.0, -10.0, 10.0),
                results_dir=results_dir,
                device=device,
                **config,
            )
    else:
        for mean_depth in MEAN_DEPTH_VALUES:
            set_seed(SEED)
            run_experiment_semi_inf(
                model_type=model_type,
                sigma=SIGMA_SEMI,
                exp_scale=mean_depth,
                seed=SEED,
                adam_iters=2000,
                lbfgs_iters=2000,
                eval_domain=(-10.0, 10.0, -10.0, 0.0),
                results_dir=results_dir,
                device=device,
                **config,
            )


if __name__ == "__main__":
    domain, model_type = sys.argv[1], sys.argv[2].upper()
    default_dir = f"results_sensitivity_{domain}_{model_type.lower()}"
    main(domain, model_type, sys.argv[3] if len(sys.argv) > 3 else default_dir)
