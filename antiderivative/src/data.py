"""Generate the antiderivative operator dataset: random smooth 1D functions
u(x) on [0, 1] as inputs, and their antiderivative G(u)(y) = int_0^y u(s) ds
as the target operator output, evaluated at random query points y.
"""
import numpy as np
import torch


def random_functions(n_funcs, n_modes=6, m_sensors=100, seed=0):
    """Sample n_funcs smooth random functions on a fixed sensor grid via a
    truncated random Fourier series (a simple stand-in for a Gaussian
    random field)."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, m_sensors)
    U = np.zeros((n_funcs, m_sensors))
    for k in range(1, n_modes + 1):
        a = rng.normal(0, 1.0 / k, size=(n_funcs, 1))
        b = rng.normal(0, 1.0 / k, size=(n_funcs, 1))
        U += a * np.sin(k * np.pi * x) + b * np.cos(k * np.pi * x)
    return x, U


def make_dataset(n_funcs=2000, m_sensors=100, n_query_per_func=1, seed=0):
    """Builds (branch_input, trunk_input, target) triples. Each function
    is paired with `n_query_per_func` random query points and their true
    antiderivative value there (via cumulative trapezoidal integration on
    the sensor grid).
    """
    rng = np.random.default_rng(seed)
    x, U = random_functions(n_funcs, m_sensors=m_sensors, seed=seed)
    dx = x[1] - x[0]

    # cumulative trapezoidal integral of each function, defined on the same grid
    G = np.concatenate([np.zeros((n_funcs, 1)),
                         np.cumsum((U[:, :-1] + U[:, 1:]) / 2 * dx, axis=1)], axis=1)

    branch_list, query_list, target_list = [], [], []
    for i in range(n_funcs):
        idx = rng.integers(0, m_sensors, size=n_query_per_func)
        for j in idx:
            branch_list.append(U[i])
            query_list.append([x[j]])
            target_list.append(G[i, j])

    branch = torch.tensor(np.array(branch_list), dtype=torch.float32)
    query = torch.tensor(np.array(query_list), dtype=torch.float32)
    target = torch.tensor(np.array(target_list), dtype=torch.float32)
    return branch, query, target, x
