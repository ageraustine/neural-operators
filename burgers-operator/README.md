# DeepONet · Burgers' Equation Solution Operator

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

A DeepONet that learns the **full spacetime solution operator** of the viscous Burgers' equation: given *any* initial condition, predict $u(x, t)$ everywhere, in one forward pass — no solver, no retraining. This is the direct operator-learning counterpart to the `burgers/` PINN in the sibling `pinn-portfolio` repo, which solves one initial condition at a time; worth reading side by side.

<p align="center"><img src="burgers_operator_result.png" width="900" alt="ground truth vs DeepONet prediction vs error, spacetime heatmaps"><br>
<sub>Run <code>train.py</code> + <code>plot.py</code> to regenerate this figure.</sub></p>

## The problem

$$
u_t + u\,u_x = \nu\, u_{xx}, \qquad x \in [0, 2\pi]\ \text{(periodic)},\ t \in [0, 1]
$$

The operator to learn is $G: u_0(x) \mapsto u(x, t)$ — the map from any smooth initial condition to the entire solution field over $[0,2\pi]\times[0,1]$, not just its value at one fixed time.

## Method

**Data generation.** Since DeepONet needs example (input, output) function pairs to train on, `data.py` first generates ~300 random smooth initial conditions (truncated Fourier series, amplitude 1–2) and solves each one with a self-contained explicit finite-volume scheme — Lax–Friedrichs flux for the advection term, central differences for diffusion — saving 41 snapshots between $t=0$ and $t=1$. This solver is deliberately simple (no external PDE library) and was verified for stability across the sampled amplitude range before being used here.

**Model.** The branch net reads $u_0$ at 128 fixed sensor points; the trunk net reads a spacetime query $(x, t) \in \mathbb{R}^2$; the combined DeepONet predicts $u(x,t)$ directly:

$$
G_\theta(u_0)(x, t) = \sum_{k=1}^{p} b_k(u_0)\, t_k(x, t) + b_0
$$

Training samples random $(x, t)$ query points from each simulated trajectory and minimizes MSE against the solver's output — the network never sees the PDE residual itself, only input/output function pairs, which is the key difference from the PINN version of this problem.

## Project structure

```
burgers-operator/
└── src/
    ├── model.py   # DeepONet: branch + trunk MLPs, 2D trunk input (x, t)
    ├── data.py    # random initial conditions + finite-volume Burgers solver
    ├── train.py   # training loop (Adam)
    └── plot.py    # ground truth vs. prediction vs. error, unseen initial condition
```

## Quickstart

```bash
pip install -r ../requirements.txt   # from repo root
cd src
python train.py --epochs 3000     # saves burgers_deeponet.pt (solver runs first, ~300 sims)
python plot.py                    # saves burgers_operator_result.png
```

## Results

| Metric | Value |
|---|---|
| Final training MSE | *fill in after training* |
| Test MSE on an unseen initial condition | *fill in after training* |
| Training time (CPU / GPU) | *fill in after training* |

## Reference

Lu, L., Jin, P., & Karniadakis, G. E. (2021). *Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators.* Nature Machine Intelligence.

## License

MIT
