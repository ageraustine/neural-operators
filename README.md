<p align="center"><img src="assets/banner.svg" width="100%" alt="Neural Operators — a PyTorch portfolio"></p>

<p align="center">
<img alt="Python" src="https://img.shields.io/badge/python-3.9%2B-blue">
<img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c">
<img alt="License" src="https://img.shields.io/badge/license-MIT-lightgrey">
</p>

Two DeepONet projects in PyTorch, each learning a **solution operator** — a network that maps an entire input *function* to an entire output *function*, rather than solving one fixed problem instance. This sits alongside the [`PINNs`](../PINNs) and [`neural-ode`](../neural-ode) repos as the third pillar of the same broader theme: putting differential equations inside a neural network's training signal.

| Project | Operator learned | Highlights |
|---|---|---|
| [`antiderivative/`](antiderivative) | $u(x) \mapsto \int_0^y u(s)\,ds$ | The canonical DeepONet example — smallest possible read |
| [`burgers-operator/`](burgers-operator) | $u_0(x) \mapsto u(x,t)$, the Burgers' PDE solution | Full spacetime operator, self-generated training data via a numerical solver |

---

## What is a Neural Operator?

A PINN (see the sibling `PINNs`) trains a network to solve **one** instance of a PDE — one initial condition, one boundary condition, one set of parameters. Ask it about a different initial condition and you're retraining from scratch. A **neural operator** instead learns the underlying *map* from inputs to solutions, so that a single trained network handles any new input in one forward pass:

<p align="center"><img src="assets/operator_vs_instance.svg" width="90%" alt="per-instance solving vs operator learning"></p>

Formally, where a PINN approximates a function $u(x) \approx u_\theta(x)$, a neural operator approximates an **operator** $G$ — a mapping between infinite-dimensional function spaces:

$$
G: u \longmapsto G(u), \qquad G_\theta(u)(y) \approx G(u)(y)
$$

**[DeepONet](https://arxiv.org/abs/1910.03193)** ([Lu, Jin & Karniadakis, 2021](https://arxiv.org/abs/1910.03193)) is the architecture used throughout this portfolio, and it operationalizes that idea with two small networks:

<p align="center"><img src="assets/deeponet_architecture.svg" width="95%" alt="DeepONet branch/trunk architecture"></p>

- The **branch net** reads the input function $u$, sampled at a fixed set of $m$ "sensor" locations, and compresses it into a feature vector $b \in \mathbb{R}^p$.
- The **trunk net** reads a query location $y$ — a point in space, or spacetime — and produces a feature vector $t \in \mathbb{R}^p$ in the same space.
- The output is their dot product, $G_\theta(u)(y) = b \cdot t + b_0$.

This design is motivated by a universal approximation theorem for operators ([Chen & Chen, 1995](https://ieeexplore.ieee.org/document/392253)): because $y$ is a free input to the trunk net, the trained model can be queried at **any** location — not just the sensor points or the training grid — the same way a PINN's output is continuous in $x$ and $t$.

**Why this matters in practice:** once trained, a DeepONet answers a *new* input function — a new initial condition, a new forcing term, a new boundary profile — in a single forward pass, with no retraining and no numerical solver in the loop. That's the trade a neural operator makes: more upfront training cost (many example input/output function pairs, generated here by a numerical solver) in exchange for near-instant inference on new instances afterward — the same trade a lookup table makes against recomputation, but across a continuous space of inputs.

**Trade-offs to know going in:** DeepONet needs a *dataset* of solved (input function, output function) pairs to train on — unlike a PINN, it can't train from the PDE residual alone in these vanilla forms, so a numerical solver (or real data) has to exist somewhere upstream. Accuracy is also bounded by how well the sensor grid and training distribution of input functions cover what you'll query at inference time; a DeepONet trained on smooth, low-amplitude initial conditions will not reliably extrapolate to wildly different ones.

---

## The two projects

<table>
<tr>
<td width="50%" valign="top">

**[`antiderivative/`](antiderivative)**
<br>*Minimal, canonical*

Learns $G(u)(y) = \int_0^y u(s)\,ds$ from random smooth functions. The cleanest possible DeepONet example, and the right place to start reading.

</td>
<td width="50%" valign="top">

**[`burgers-operator/`](burgers-operator)**
<br>*Full spacetime PDE operator*

Learns to map an initial condition $u_0(x)$ directly to the entire Burgers' equation solution field $u(x,t)$ — trained on solutions from a self-contained numerical solver, then evaluated on initial conditions it never saw.

</td>
</tr>
</table>

---

## Repository structure

```
deeponet-portfolio/
├── assets/
│   ├── banner.svg
│   ├── deeponet_architecture.svg
│   └── operator_vs_instance.svg
├── antiderivative/
│   ├── README.md
│   └── src/{model,data,train,plot}.py
├── burgers-operator/
│   ├── README.md
│   └── src/{model,data,train,plot}.py
├── requirements.txt
└── LICENSE
```

Each subfolder is independent, with its own README covering the specific operator, architecture, and expected results; only `requirements.txt` and `LICENSE` are shared.

## Quickstart

```bash
git clone <this-repo>
cd deeponet-portfolio
pip install -r requirements.txt

# pick a project
cd antiderivative/src        # or burgers-operator/src
python train.py
python plot.py
```

Both projects use the same `DeepONet` pattern: a branch net over fixed sensors, a trunk net over query coordinates, combined by a dot product — see each project's `model.py`.

## References

- Lu, L., Jin, P., & Karniadakis, G. E. (2021). [*Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators*](https://arxiv.org/abs/1910.03193). Nature Machine Intelligence.
- Chen, T., & Chen, H. (1995). [*Universal approximation to nonlinear operators by neural networks with arbitrary activation functions*](https://ieeexplore.ieee.org/document/392253). IEEE Transactions on Neural Networks.

## License

MIT — see [LICENSE](LICENSE).
