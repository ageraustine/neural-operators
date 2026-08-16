"""DeepONet for the Burgers' equation solution operator.

Branch net encodes the initial condition u0(x), sampled at fixed sensors.
Trunk net encodes a spacetime query point (x, t). The combined network
approximates G(u0)(x, t) = u(x, t), the full solution field for the given
initial condition -- not just a single fixed time slice.
"""
import torch
import torch.nn as nn


def mlp(sizes, activation=nn.ReLU):
    layers = []
    for i in range(len(sizes) - 2):
        layers += [nn.Linear(sizes[i], sizes[i + 1]), activation()]
    layers += [nn.Linear(sizes[-2], sizes[-1])]
    return nn.Sequential(*layers)


class DeepONet(nn.Module):
    def __init__(self, m_sensors, trunk_in_dim=2, p=100,
                 branch_hidden=(128, 128, 128), trunk_hidden=(128, 128, 128)):
        super().__init__()
        self.branch = mlp([m_sensors, *branch_hidden, p])
        self.trunk = mlp([trunk_in_dim, *trunk_hidden, p])
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, u_sensors, xt_query):
        """u_sensors: (batch, m). xt_query: (batch, 2) = (x, t).
        Returns: (batch,) predicted u(x, t)."""
        b = self.branch(u_sensors)
        t = self.trunk(xt_query)
        return torch.sum(b * t, dim=-1) + self.bias
