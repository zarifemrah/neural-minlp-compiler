"""Smooth teacher networks and ReLU student networks with float64 weight export."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn


def default_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SmoothTeacherMLP(nn.Module):
    """High-capacity smooth SiLU MLP teacher."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dims: tuple[int, ...] = (64, 64, 64)):
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(d, h))
            layers.append(nn.SiLU())
            d = h
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReLUStudentMLP(nn.Module):
    """Compact ReLU MLP student suitable for exact MILP compilation."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dims: tuple[int, ...] = (32, 32)):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden_dims = hidden_dims
        self.linears = nn.ModuleList()
        d = in_dim
        for h in hidden_dims:
            self.linears.append(nn.Linear(d, h))
            d = h
        self.linears.append(nn.Linear(d, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.linears[:-1]:
            h = torch.relu(layer(h))
        return self.linears[-1](h)

    def forward_with_preactivations(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """Return (output, list_of_preactivations, list_of_postactivations)."""
        pre_acts: list[torch.Tensor] = []
        post_acts: list[torch.Tensor] = [x]
        h = x
        for layer in self.linears[:-1]:
            z = layer(h)
            pre_acts.append(z)
            h = torch.relu(z)
            post_acts.append(h)
        out = self.linears[-1](h)
        return out, pre_acts, post_acts


@dataclass
class ExtractedReLUNet:
    """Float64 numpy representation of a ReLU MLP for MILP compilation."""

    weights: list[np.ndarray]  # length L+1, weights[l] has shape (out_l, in_l)
    biases: list[np.ndarray]   # length L+1, biases[l] has shape (out_l,)

    @property
    def num_hidden_layers(self) -> int:
        return len(self.weights) - 1

    @property
    def in_dim(self) -> int:
        return int(self.weights[0].shape[1])

    @property
    def out_dim(self) -> int:
        return int(self.weights[-1].shape[0])

    @property
    def hidden_dims(self) -> tuple[int, ...]:
        return tuple(int(w.shape[0]) for w in self.weights[:-1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Exact float64 forward pass."""
        h = np.asarray(X, dtype=np.float64)
        single = h.ndim == 1
        if single:
            h = h[None, :]
        for W, b in zip(self.weights[:-1], self.biases[:-1]):
            h = np.maximum(0.0, h @ W.T + b)
        out = h @ self.weights[-1].T + self.biases[-1]
        return out[0] if single else out


def extract_relu_net(
    model: ReLUStudentMLP,
    x_mean: np.ndarray | None = None,
    x_std: np.ndarray | None = None,
    y_mean: np.ndarray | None = None,
    y_std: np.ndarray | None = None,
) -> ExtractedReLUNet:
    """Export float64 weights and biases from a PyTorch ReLUStudentMLP.

    If affine input/output normalization stats are provided, folds them exactly into
    the first and last linear layers so the exported network operates directly on
    raw (unnormalized) decision variables with zero extra MILP variables.
    """
    weights = [layer.weight.detach().cpu().numpy().astype(np.float64) for layer in model.linears]
    biases = [layer.bias.detach().cpu().numpy().astype(np.float64) for layer in model.linears]

    if x_mean is not None and x_std is not None:
        xm = np.asarray(x_mean, dtype=np.float64)
        xs = np.asarray(x_std, dtype=np.float64)
        # W0 @ ((x - xm) / xs) + b0 = (W0 / xs) @ x + (b0 - W0 @ (xm / xs))
        biases[0] = biases[0] - weights[0] @ (xm / xs)
        weights[0] = weights[0] / xs[None, :]

    if y_mean is not None and y_std is not None:
        ym = np.asarray(y_mean, dtype=np.float64).reshape(-1)
        ys = np.asarray(y_std, dtype=np.float64).reshape(-1)
        weights[-1] = weights[-1] * ys[:, None]
        biases[-1] = biases[-1] * ys + ym

    return ExtractedReLUNet(weights=weights, biases=biases)


def train_smooth_teacher(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    hidden_dims: tuple[int, ...] = (64, 64, 64),
    epochs: int = 400,
    lr: float = 3e-3,
    batch_size: int = 256,
    seed: int = 42,
) -> SmoothTeacherMLP:
    """Train a smooth SiLU teacher MLP on (X_train, Y_train) with internal input/output standardization."""
    torch.manual_seed(seed)
    device = torch.device("cpu")
    in_dim = X_train.shape[1]
    Y_2d = Y_train.reshape(-1, 1) if Y_train.ndim == 1 else Y_train
    out_dim = Y_2d.shape[1]

    x_mean = X_train.mean(axis=0)
    x_std = X_train.std(axis=0) + 1e-6
    y_mean = Y_2d.mean(axis=0)
    y_std = Y_2d.std(axis=0) + 1e-6

    Xn = (X_train - x_mean) / x_std
    Yn = (Y_2d - y_mean) / y_std

    model = SmoothTeacherMLP(in_dim, out_dim, hidden_dims=hidden_dims).to(device)
    model.register_buffer("x_mean", torch.tensor(x_mean, dtype=torch.float32))
    model.register_buffer("x_std", torch.tensor(x_std, dtype=torch.float32))
    model.register_buffer("y_mean", torch.tensor(y_mean, dtype=torch.float32))
    model.register_buffer("y_std", torch.tensor(y_std, dtype=torch.float32))

    X_t = torch.tensor(Xn, dtype=torch.float32, device=device)
    Y_t = torch.tensor(Yn, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.MSELoss()

    n = X_t.shape[0]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=rng)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            pred = model(X_t[idx])
            loss = loss_fn(pred, Y_t[idx])
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    return model
