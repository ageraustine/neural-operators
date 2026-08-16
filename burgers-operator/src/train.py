"""Train a DeepONet to approximate the Burgers' equation solution operator

    G: u0(x)  |->  u(x, t)

across many different initial conditions at once. Unlike a PINN (which
solves one fixed initial condition), this network takes a *new* initial
condition as input at inference time and predicts the full solution field
in a single forward pass -- no retraining or re-solving required.

Run:
    python src/train.py --epochs 3000
"""
import argparse
import torch

from model import DeepONet
from data import make_dataset, N_X


def train(epochs=3000, lr=1e-3, batch_size=512, n_funcs=300, device="cpu"):
    branch, query, target, x, t_grid = make_dataset(n_funcs=n_funcs, n_query_per_func=200)
    branch, query, target = branch.to(device), query.to(device), target.to(device)

    model = DeepONet(m_sensors=N_X, trunk_in_dim=2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    n = branch.shape[0]
    for epoch in range(1, epochs + 1):
        idx = torch.randint(0, n, (batch_size,))
        opt.zero_grad()
        pred = model(branch[idx], query[idx])
        loss = torch.mean((pred - target[idx]) ** 2)
        loss.backward()
        opt.step()

        if epoch % 300 == 0:
            print(f"epoch {epoch:5d}  loss {loss.item():.4e}")

    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--n_funcs", type=int, default=300,
                         help="number of training initial conditions (solver runs are the main cost)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = train(epochs=args.epochs, lr=args.lr, n_funcs=args.n_funcs, device=device)
    torch.save(model.state_dict(), "burgers_deeponet.pt")
    print("Saved model to burgers_deeponet.pt")
