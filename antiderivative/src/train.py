"""Train a DeepONet to approximate the antiderivative operator

    G(u)(y) = int_0^y u(s) ds

The network sees many different input functions u, each paired with a
handful of (query point, true integral value) pairs -- it never sees the
same function+query combination twice, and must generalize to *new*,
unseen functions at test time.

Run:
    python src/train.py --epochs 2000
"""
import argparse
import torch

from model import DeepONet
from data import make_dataset

M_SENSORS = 100


def train(epochs=2000, lr=1e-3, batch_size=256, n_funcs=2000, device="cpu"):
    branch, query, target, x = make_dataset(n_funcs=n_funcs, m_sensors=M_SENSORS,
                                             n_query_per_func=5)
    branch, query, target = branch.to(device), query.to(device), target.to(device)

    model = DeepONet(m_sensors=M_SENSORS, trunk_in_dim=1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    n = branch.shape[0]
    for epoch in range(1, epochs + 1):
        idx = torch.randint(0, n, (batch_size,))
        opt.zero_grad()
        pred = model(branch[idx], query[idx])
        loss = torch.mean((pred - target[idx]) ** 2)
        loss.backward()
        opt.step()

        if epoch % 200 == 0:
            print(f"epoch {epoch:5d}  loss {loss.item():.4e}")

    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = train(epochs=args.epochs, lr=args.lr, device=device)
    torch.save(model.state_dict(), "antiderivative_deeponet.pt")
    print("Saved model to antiderivative_deeponet.pt")
