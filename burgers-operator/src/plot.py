"""Evaluate the trained DeepONet on a brand-new initial condition (never
seen during training) by querying it over the full (x, t) grid, and
compare the predicted spacetime solution against the numerical solver.

Run after training:
    python src/plot.py
"""
import numpy as np
import matplotlib.pyplot as plt
import torch

from model import DeepONet
from data import random_ic, solve_burgers, N_X, L, DT, N_STEPS, SAVE_EVERY


def plot_solution(model_path="burgers_deeponet.pt"):
    model = DeepONet(m_sensors=N_X, trunk_in_dim=2)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    x = np.linspace(0, L, N_X, endpoint=False)
    dx = L / N_X
    _, u0 = random_ic(seed=999999)  # unseen during training
    true_snaps = solve_burgers(u0, dx=dx)  # (n_snaps, N_X)
    n_snaps = true_snaps.shape[0]
    t_grid = np.linspace(0, DT * N_STEPS, n_snaps)

    X, T = np.meshgrid(x, t_grid)
    with torch.no_grad():
        branch = torch.tensor(u0, dtype=torch.float32).unsqueeze(0).repeat(X.size, 1)
        query = torch.tensor(np.stack([X.ravel(), T.ravel()], axis=1), dtype=torch.float32)
        pred = model(branch, query).numpy().reshape(X.shape)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    vmax = np.max(np.abs(true_snaps))
    error = np.abs(true_snaps - pred)
    panels = [
        (true_snaps, "Numerical solver (ground truth)", -vmax, vmax, "RdBu"),
        (pred, "DeepONet prediction", -vmax, vmax, "RdBu"),
        (error, "Absolute error", 0, error.max(), "viridis"),
    ]
    for ax, (Z, title, vmin, vmax_, cmap) in zip(axes, panels):
        im = ax.pcolormesh(T, X, Z, cmap=cmap, shading="auto", vmin=vmin, vmax=vmax_)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("t")
        ax.set_ylabel("x")
        fig.colorbar(im, ax=ax)

    fig.suptitle("Burgers' equation operator: unseen initial condition")
    plt.tight_layout()
    plt.savefig("burgers_operator_result.png", dpi=150)
    print("Saved plot to burgers_operator_result.png")


if __name__ == "__main__":
    plot_solution()
