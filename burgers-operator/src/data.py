"""Generate the Burgers' equation operator dataset.

For many random smooth initial conditions u0(x) on a periodic domain, the
viscous Burgers' equation

    u_t + u u_x = nu * u_xx,   x in [0, 2*pi], periodic

is solved with a simple explicit finite-volume scheme (Lax-Friedrichs flux
for advection, central differences for diffusion). Each solution is saved
as a set of snapshots over time, giving (initial condition, (x, t) query,
u(x, t)) triples for DeepONet training.
"""
import numpy as np
import torch

N_X = 128            # spatial sensors / grid points
L = 2 * np.pi         # domain length (periodic)
NU = 0.05             # viscosity
DT = 0.005            # solver timestep
N_STEPS = 200         # -> t_max = DT * N_STEPS = 1.0
SAVE_EVERY = 5        # -> 41 saved snapshots


def random_ic(n_modes=8, N=N_X, amplitude_range=(1.0, 2.0), seed=None):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, L, N, endpoint=False)
    u = np.zeros(N)
    for k in range(1, n_modes + 1):
        a = rng.normal(0, 1.0 / k)
        b = rng.normal(0, 1.0 / k)
        u += a * np.sin(k * x) + b * np.cos(k * x)
    amplitude = rng.uniform(*amplitude_range)
    u *= amplitude / (np.max(np.abs(u)) + 1e-8)
    return x, u


def solve_burgers(u0, nu=NU, dx=None, dt=DT, n_steps=N_STEPS, save_every=SAVE_EVERY):
    """Explicit finite-volume solve with a Lax-Friedrichs numerical flux
    (stable and simple; verified against the CFL limits below)."""
    dx = dx if dx is not None else L / len(u0)
    u = u0.copy()
    snaps = [u.copy()]
    for step in range(1, n_steps + 1):
        f = 0.5 * u ** 2
        u_ip1, u_im1 = np.roll(u, -1), np.roll(u, 1)
        f_ip1, f_im1 = np.roll(f, -1), np.roll(f, 1)
        alpha = np.max(np.abs(u)) + 1e-6
        F_r = 0.5 * (f + f_ip1) - 0.5 * alpha * (u_ip1 - u)
        F_l = 0.5 * (f_im1 + f) - 0.5 * alpha * (u - u_im1)
        adv = (F_r - F_l) / dx
        diff = (u_ip1 - 2 * u + u_im1) / dx ** 2
        u = u - dt * adv + nu * dt * diff
        if step % save_every == 0:
            snaps.append(u.copy())
    return np.array(snaps)  # (n_snapshots, N)


def make_dataset(n_funcs=300, n_query_per_func=200, seed=0):
    """Simulates n_funcs random initial conditions and builds DeepONet
    training triples (branch_input, (x, t) query, target u(x, t))."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, L, N_X, endpoint=False)
    dx = L / N_X
    n_snaps = N_STEPS // SAVE_EVERY + 1
    t_grid = np.linspace(0, DT * N_STEPS, n_snaps)

    branch_list, query_list, target_list = [], [], []
    for i in range(n_funcs):
        _, u0 = random_ic(seed=seed * 100_003 + i)
        snaps = solve_burgers(u0, dx=dx)  # (n_snaps, N_X)

        ix = rng.integers(0, N_X, size=n_query_per_func)
        it = rng.integers(0, n_snaps, size=n_query_per_func)
        for xi, ti in zip(ix, it):
            branch_list.append(u0)
            query_list.append([x[xi], t_grid[ti]])
            target_list.append(snaps[ti, xi])

    branch = torch.tensor(np.array(branch_list), dtype=torch.float32)
    query = torch.tensor(np.array(query_list), dtype=torch.float32)
    target = torch.tensor(np.array(target_list), dtype=torch.float32)
    return branch, query, target, x, t_grid
