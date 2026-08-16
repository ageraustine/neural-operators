"""DeepONet: a branch network encodes the input function (sampled at fixed
sensor points), a trunk network encodes the query location, and the two
feature vectors are combined by a dot product to produce the operator's
output at that location.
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
    def __init__(self, m_sensors, trunk_in_dim=1, p=64,
                 branch_hidden=(128, 128), trunk_hidden=(128, 128)):
        super().__init__()
        self.branch = mlp([m_sensors, *branch_hidden, p])
        self.trunk = mlp([trunk_in_dim, *trunk_hidden, p])
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, u_sensors, y_query):
        """u_sensors: (batch, m) function values at fixed sensors.
        y_query: (batch, trunk_in_dim) query coordinates.
        Returns: (batch,) predicted operator output G(u)(y).
        """
        b = self.branch(u_sensors)          # (batch, p)
        t = self.trunk(y_query)             # (batch, p)
        return torch.sum(b * t, dim=-1) + self.bias
