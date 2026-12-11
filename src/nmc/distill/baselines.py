"""Baseline ReLU student distillation: Vanilla MSE (B1/B2) and Tsay (2026) RIT (B3)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from nmc.teachers.models import ReLUStudentMLP


def _torch_ibp_triangle_loss(
    model: ReLUStudentMLP,
    x_lb: torch.Tensor,
    x_ub: torch.Tensor,
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
    """Differentiable IBP pre-activation bounds and ReLU triangle-height penalty."""
    cur_lb = x_lb
    cur_ub = x_ub
    total_tri = torch.tensor(0.0, dtype=x_lb.dtype, device=x_lb.device)
    layer_bounds: list[tuple[torch.Tensor, torch.Tensor]] = []

    for layer in model.linears[:-1]:
        W = layer.weight
        b = layer.bias
        W_pos = torch.clamp(W, min=0.0)
        W_neg = torch.clamp(W, max=0.0)
        p_lb = W_pos @ cur_lb + W_neg @ cur_ub + b
        p_ub = W_pos @ cur_ub + W_neg @ cur_lb + b
        layer_bounds.append((p_lb, p_ub))

        # Exact vertical height of the ReLU triangle relaxation: (-L)*U / (U - L) for L < 0 < U
        neg_l = torch.relu(-p_lb)
        pos_u = torch.relu(p_ub)
        tri_h = (neg_l * pos_u) / (neg_l + pos_u + 1e-6)
        total_tri = total_tri + tri_h.sum()

        cur_lb = torch.relu(p_lb)
        cur_ub = torch.relu(p_ub)

    return total_tri, layer_bounds


def distill_standard(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    hidden_dims: tuple[int, ...] = (32, 32),
    epochs: int = 350,
    lr: float = 3e-3,
    batch_size: int = 256,
    seed: int = 42,
) -> tuple[ReLUStudentMLP, dict[str, np.ndarray]]:
    """B1/B2 Baseline: Standard MSE distillation into a ReLU student (normalized training)."""
    torch.manual_seed(seed)
    in_dim = X_train.shape[1]
    Y_2d = Y_train.reshape(-1, 1) if Y_train.ndim == 1 else Y_train
    out_dim = Y_2d.shape[1]

    x_mean = X_train.mean(axis=0)
    x_std = X_train.std(axis=0) + 1e-6
    y_mean = Y_2d.mean(axis=0)
    y_std = Y_2d.std(axis=0) + 1e-6

    Xn = (X_train - x_mean) / x_std
    Yn = (Y_2d - y_mean) / y_std

    model = ReLUStudentMLP(in_dim, out_dim, hidden_dims=hidden_dims)
    X_t = torch.tensor(Xn, dtype=torch.float32)
    Y_t = torch.tensor(Yn, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.MSELoss()

    n = X_t.shape[0]
    rng = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=rng)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(X_t[idx]), Y_t[idx])
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    stats = {"x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std}
    return model, stats


def distill_tsay_rit(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    x_lb: np.ndarray,
    x_ub: np.ndarray,
    hidden_dims: tuple[int, ...] = (32, 32),
    epochs: int = 350,
    lr: float = 3e-3,
    batch_size: int = 256,
    lambda_tri: float = 3e-3,
    lambda_l1: float = 1e-4,
    seed: int = 42,
) -> tuple[ReLUStudentMLP, dict[str, np.ndarray]]:
    """B3 Baseline: Tsay (2026)-style Relaxation-Informed Training on normalized box bounds."""
    torch.manual_seed(seed)
    in_dim = X_train.shape[1]
    Y_2d = Y_train.reshape(-1, 1) if Y_train.ndim == 1 else Y_train
    out_dim = Y_2d.shape[1]

    x_mean = X_train.mean(axis=0)
    x_std = X_train.std(axis=0) + 1e-6
    y_mean = Y_2d.mean(axis=0)
    y_std = Y_2d.std(axis=0) + 1e-6

    Xn = (X_train - x_mean) / x_std
    Yn = (Y_2d - y_mean) / y_std
    lb_n = (x_lb - x_mean) / x_std
    ub_n = (x_ub - x_mean) / x_std

    model = ReLUStudentMLP(in_dim, out_dim, hidden_dims=hidden_dims)
    X_t = torch.tensor(Xn, dtype=torch.float32)
    Y_t = torch.tensor(Yn, dtype=torch.float32)
    lb_t = torch.tensor(lb_n, dtype=torch.float32)
    ub_t = torch.tensor(ub_n, dtype=torch.float32)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.MSELoss()

    n = X_t.shape[0]
    rng = torch.Generator().manual_seed(seed)
    warmup = epochs // 4

    model.train()
    for ep in range(epochs):
        ramp = 0.0 if ep < warmup else min(1.0, (ep - warmup) / max(1, epochs // 2))
        perm = torch.randperm(n, generator=rng)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            pred = model(X_t[idx])
            mse = loss_fn(pred, Y_t[idx])
            tri_loss, _ = _torch_ibp_triangle_loss(model, lb_t, ub_t)
            l1_loss = sum(layer.weight.abs().sum() for layer in model.linears)
            loss = mse + ramp * (lambda_tri * tri_loss + lambda_l1 * l1_loss)
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    stats = {"x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std}
    return model, stats
