# DeepONet · Antiderivative Operator

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

The canonical DeepONet example: learn the **antiderivative operator**, $G(u)(y) = \int_0^y u(s)\,ds$, from random input functions. This is the smallest possible version of operator learning — a good place to start before `burgers-operator/`.

<p align="center"><img src="antiderivative_result.png" width="720" alt="input functions and their predicted vs true antiderivative"><br>
<sub>Run <code>train.py</code> + <code>plot.py</code> to regenerate this figure.</sub></p>

## The problem

$$
G(u)(y) = \int_0^y u(s)\,ds, \qquad x, y \in [0, 1]
$$

Training functions $u(x)$ are random smooth curves generated as truncated Fourier series (a simple stand-in for a Gaussian random field). The network is never given the integral formula — it only sees $(u, y, G(u)(y))$ triples for many different $u$ and must generalize to **new** functions it has never seen.

## Method

A vanilla DeepONet: the branch net reads $u$ sampled at 100 fixed sensor points on $[0,1]$; the trunk net reads a query point $y$; their outputs are combined by a dot product plus bias:

$$
G_\theta(u)(y) = \sum_{k=1}^{p} b_k(u)\, t_k(y) + b_0
$$

Each training step samples a batch of (function, query point) pairs across many different functions — the true integral value at each query is computed once via cumulative trapezoidal integration when the dataset is built.

## Project structure

```
antiderivative/
└── src/
    ├── model.py   # DeepONet: branch + trunk MLPs
    ├── data.py    # random function generator + antiderivative labels
    ├── train.py   # training loop (Adam)
    └── plot.py    # true vs. predicted antiderivative on unseen functions
```

## Quickstart

```bash
pip install -r ../requirements.txt   # from repo root
cd src
python train.py --epochs 2000     # saves antiderivative_deeponet.pt
python plot.py                    # saves antiderivative_result.png
```

## Results

| Metric | Value |
|---|---|
| Final training MSE | *fill in after training* |
| Test MSE on unseen functions | *fill in after training* |
| Training time (CPU / GPU) | *fill in after training* |

## Reference

Lu, L., Jin, P., & Karniadakis, G. E. (2021). *Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators.* Nature Machine Intelligence.

## License

MIT
