"""Polyhedral-Tight Distillation (PTD): Polytope-aware, L1-sparse, & P-split partition-aligned training."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from nmc.teachers.models import ReLUStudentMLP


def _partition_alignment_loss(
    W: torch.Tensor,
    prev_lb: torch.Tensor,
    prev_ub: torch.Tensor,
    n_splits: int = 3,
) -> torch.Tensor:
    """Differentiable Partition-Alignment Regularizer R_{P-align}(W) (Section 3.1).

    Penalizes opposing-sign cancellation across P partitions so P-split approaches
    the single-neuron ideal convex hull at small P.
    """
    n_out, n_in = W.shape
    P = min(max(1, n_splits), n_in)
    if P <= 1:
        return torch.tensor(0.0, dtype=W.dtype, device=W.device)

    width = torch.clamp(prev_ub - prev_lb, min=1e-6)
    signed_span = W * width.unsqueeze(0)
    sorted_span, _ = torch.sort(signed_span, dim=1)

    splits = torch.tensor_split(sorted_span, P, dim=1)
    cancel_penalty = torch.tensor(0.0, dtype=W.dtype, device=W.device)
    for blk in splits:
        if blk.shape[1] == 0:
            continue
        blk_abs_sum = blk.abs().sum(dim=1)
        blk_net_abs = blk.sum(dim=1).abs()
        cancel_penalty = cancel_penalty + (blk_abs_sum - blk_net_abs).mean()

    return cancel_penalty


def _polytope_ibp_bounds_torch(
    model: ReLUStudentMLP,
    lb_t: torch.Tensor,
    ub_t: torch.Tensor,
    pre_acts: list[torch.Tensor] | None = None,
    n_splits: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
    """Compute polytope-box IBP triangle-height loss and P-alignment loss."""
    cur_lb, cur_ub = lb_t, ub_t
    tri_loss = torch.tensor(0.0, dtype=lb_t.dtype, device=lb_t.device)
    palign_loss = torch.tensor(0.0, dtype=lb_t.dtype, device=lb_t.device)
    bounds_list: list[tuple[torch.Tensor, torch.Tensor]] = []

    for ell, layer in enumerate(model.linears[:-1]):
        W = layer.weight
        b = layer.bias
        W_pos = torch.clamp(W, min=0.0)
        W_neg = torch.clamp(W, max=0.0)
        ibp_lb = W_pos @ cur_lb + W_neg @ cur_ub + b
        ibp_ub = W_pos @ cur_ub + W_neg @ cur_lb + b
        bounds_list.append((ibp_lb, ibp_ub))

        # Use true IBP bounds (tightened by polytope box [lb_t, ub_t]) for exact MILP alignment
        neg_l = torch.relu(-ibp_lb)
        pos_u = torch.relu(ibp_ub)
        tri_h = (neg_l * pos_u) / (neg_l + pos_u + 1e-6)

        # Weight by normalized downstream sensitivity
        out_norm = model.linears[ell + 1].weight.abs().mean(dim=0).detach() + 0.05
        out_norm = out_norm / (out_norm.mean() + 1e-6)
        tri_loss = tri_loss + (out_norm * tri_h).sum()

        # Only apply P-alignment to unstable neurons (where P-split matters)
        unstable_mask = ((ibp_lb < 0.0) & (ibp_ub > 0.0)).detach()
        if unstable_mask.any():
            palign_loss = palign_loss + _partition_alignment_loss(
                W[unstable_mask], cur_lb, cur_ub, n_splits=n_splits
            )

        cur_lb = torch.relu(ibp_lb)
        cur_ub = torch.relu(ibp_ub)

    return tri_loss, palign_loss, bounds_list


def distill_ptd(
    X_poly: np.ndarray,
    Y_poly: np.ndarray,
    x_lb: np.ndarray,
    x_ub: np.ndarray,
    hidden_dims: tuple[int, ...] = (32, 32),
    n_splits: int = 2,
    epochs: int = 400,
    lr: float = 3e-3,
    batch_size: int = 256,
    lambda_tri: float = 4e-3,
    lambda_palign: float = 0.0,
    lambda_l1: float = 1e-4,
    seed: int = 42,
) -> tuple[ReLUStudentMLP, dict[str, np.ndarray]]:
    """Two-Phase Polyhedral-Tight Distillation (PTD) over operational polytope X(xi).

    Phase 1 (75% epochs): Joint MSE + polytope-box IBP triangle-height penalty + L1 sparsity.
    Phase 2 (25% epochs): Magnitude pruning (|w| < 1e-3) + low-LR fidelity recovery fine-tuning
        while preserving stabilized (dead/linear) neurons.
    """
    torch.manual_seed(seed)
    in_dim = X_poly.shape[1]
    Y_2d = Y_poly.reshape(-1, 1) if Y_poly.ndim == 1 else Y_poly
    out_dim = Y_2d.shape[1]

    x_mean = X_poly.mean(axis=0)
    x_std = X_poly.std(axis=0) + 1e-6
    y_mean = Y_2d.mean(axis=0)
    y_std = Y_2d.std(axis=0) + 1e-6

    Xn = (X_poly - x_mean) / x_std
    Yn = (Y_2d - y_mean) / y_std
    lb_n = (x_lb - x_mean) / x_std
    ub_n = (x_ub - x_mean) / x_std

    model = ReLUStudentMLP(in_dim, out_dim, hidden_dims=hidden_dims)
    X_t = torch.tensor(Xn, dtype=torch.float32)
    Y_t = torch.tensor(Yn, dtype=torch.float32)
    lb_t = torch.tensor(lb_n, dtype=torch.float32)
    ub_t = torch.tensor(ub_n, dtype=torch.float32)

    n = X_t.shape[0]
    rng = torch.Generator().manual_seed(seed)
    loss_fn = nn.MSELoss()

    # Phase 1: Joint polyhedral-tight distillation
    phase1_epochs = int(0.75 * epochs)
    warmup = phase1_epochs // 4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=phase1_epochs, eta_min=lr * 0.1)

    model.train()
    for ep in range(phase1_epochs):
        ramp = 0.0 if ep < warmup else min(1.0, (ep - warmup) / max(1, phase1_epochs // 2))
        perm = torch.randperm(n, generator=rng)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            pred = model(X_t[idx])
            mse = loss_fn(pred, Y_t[idx])

            if ramp > 0.0:
                tri_loss, palign_loss, _ = _polytope_ibp_bounds_torch(
                    model, lb_t, ub_t, n_splits=n_splits
                )
                l1_loss = sum(layer.weight.abs().sum() for layer in model.linears)
                loss = mse + ramp * (
                    lambda_tri * tri_loss + lambda_palign * palign_loss + lambda_l1 * l1_loss
                )
            else:
                loss = mse

            loss.backward()
            opt.step()
        sched.step()

    # Phase 2: Prune near-zero weights & run low-LR accuracy recovery fine-tuning
    # while keeping triangle penalty active on unstable neurons so they don't re-destabilize
    with torch.no_grad():
        for layer in model.linears[:-1]:
            small = layer.weight.abs() < 1e-3
            layer.weight[small] = 0.0

    phase2_epochs = epochs - phase1_epochs
    opt2 = torch.optim.AdamW(model.parameters(), lr=lr * 0.25, weight_decay=0.0)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(1, phase2_epochs))
    for _ in range(phase2_epochs):
        perm = torch.randperm(n, generator=rng)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt2.zero_grad()
            pred = model(X_t[idx])
            mse = loss_fn(pred, Y_t[idx])
            tri_loss, palign_loss, _ = _polytope_ibp_bounds_torch(
                model, lb_t, ub_t, n_splits=n_splits
            )
            loss = mse + 0.5 * lambda_tri * tri_loss + 0.5 * lambda_palign * palign_loss
            loss.backward()
            opt2.step()
        sched2.step()

    model.eval()
    stats = {"x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std}
    return model, stats
