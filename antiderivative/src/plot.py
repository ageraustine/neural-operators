"""Evaluate the trained DeepONet on brand-new random functions (never seen
during training) and compare its predicted antiderivative, queried on a
dense grid, against the true integral.

Run after training:
    python src/plot.py
"""
import numpy as np
import matplotlib.pyplot as plt
import torch

from model import DeepONet
from data import random_functions

M_SENSORS = 100


def plot_solution(model_path="antiderivative_deeponet.pt", n_show=4):
    model = DeepONet(m_sensors=M_SENSORS, trunk_in_dim=1)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    # fresh functions, disjoint seed from training data
    x, U = random_functions(n_show, m_sensors=M_SENSORS, seed=12345)
    dx = x[1] - x[0]
    G_true = np.concatenate([np.zeros((n_show, 1)),
                              np.cumsum((U[:, :-1] + U[:, 1:]) / 2 * dx, axis=1)], axis=1)

    x_dense = np.linspace(0, 1, 300)
    branch = torch.tensor(U, dtype=torch.float32)

    fig, axes = plt.subplots(n_show, 2, figsize=(9, 2.3 * n_show))
    for i in range(n_show):
        with torch.no_grad():
            query = torch.tensor(x_dense, dtype=torch.float32).unsqueeze(1)
            b_rep = branch[i:i + 1].repeat(len(x_dense), 1)
            pred = model(b_rep, query).numpy()

        axes[i, 0].plot(x, U[i], color="tab:red")
        axes[i, 0].set_ylabel(f"u_{i}(x)")
        axes[i, 1].plot(x, G_true[i], color="black", lw=2, label="true" if i == 0 else None)
        axes[i, 1].plot(x_dense, pred, "--", color="tab:blue", lw=2,
                        label="DeepONet" if i == 0 else None)
        axes[i, 1].set_ylabel(f"G(u_{i})(y)")
    axes[0, 0].set_title("Input function u(x)")
    axes[0, 1].set_title("Antiderivative: true vs. predicted")
    axes[0, 1].legend(fontsize=9)
    axes[-1, 0].set_xlabel("x")
    axes[-1, 1].set_xlabel("y")

    plt.tight_layout()
    plt.savefig("antiderivative_result.png", dpi=150)
    print("Saved plot to antiderivative_result.png")


if __name__ == "__main__":
    plot_solution()
