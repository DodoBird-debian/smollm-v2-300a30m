"""Pure-PyTorch GPU SparseInt8AdamW and synchronized FP16 AMP DualOptimizerStepper."""
from __future__ import annotations

from typing import Iterable
import torch
from torch import nn


class SparseInt8AdamW(torch.optim.Optimizer):
    """In-VRAM row-wise quantized sparse AdamW for 196M embedding table rows.

    State per parameter [N_rows, D]:
      - m_q:     int8   [N_rows, D]  (signed quantized first moment, -127..127)
      - scale_m: fp32   [N_rows]     (FP32 per-row absmax scale; prevents FP16 underflow)
      - s_q:     uint8  [N_rows, D]  (unsigned quantized sqrt(v), 0..255; halves dynamic range)
      - scale_s: fp32   [N_rows]     (FP32 per-row max scale for sqrt(v))
      - step:    int32  [N_rows]     (per-row update counter for exact Adam bias correction)

    Only touched unique rows in the coalesced sparse COO gradient are dequantized and updated.
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 1.5e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        max_row_grad_norm: float = 1.0,
    ):
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            max_row_grad_norm=max_row_grad_norm,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def _init_state(self, p: nn.Parameter) -> dict[str, torch.Tensor]:
        n_rows, dim = p.shape
        device = p.device
        state = {
            "m_q": torch.zeros((n_rows, dim), dtype=torch.int8, device=device),
            "scale_m": torch.zeros((n_rows,), dtype=torch.float32, device=device),
            "s_q": torch.zeros((n_rows, dim), dtype=torch.uint8, device=device),
            "scale_s": torch.zeros((n_rows,), dtype=torch.float32, device=device),
            "step": torch.zeros((n_rows,), dtype=torch.int32, device=device),
        }
        self.state[p] = state
        return state

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            max_norm = group["max_row_grad_norm"]

            for p in group["params"]:
                grad = getattr(p, "_coalesced_grad", None)
                if grad is None:
                    if p.grad is None:
                        continue
                    grad = p.grad.coalesce() if p.grad.is_sparse else p.grad
                if not grad.is_sparse:
                    raise ValueError("SparseInt8AdamW expects sparse COO gradients")

                idx = grad.indices()[0]
                if idx.numel() == 0:
                    continue
                gv = grad.values().float()

                # Optional per-row gradient norm clipping
                if max_norm > 0.0:
                    norms = gv.norm(dim=-1, keepdim=True)
                    gv = gv * (max_norm / norms.clamp_min(max_norm))

                state = self.state.get(p)
                if state is None:
                    state = self._init_state(p)

                # Per-row step count for exact bias correction on rare rows
                step_r = state["step"].index_select(0, idx) + 1
                state["step"].index_copy_(0, idx, step_r)

                # Dequantize m (int8 * fp32 scale_m / 127) and sqrt(v) (uint8 * fp32 scale_s / 255)
                scale_m = state["scale_m"].index_select(0, idx).unsqueeze(-1)
                scale_s = state["scale_s"].index_select(0, idx).unsqueeze(-1)
                m = state["m_q"].index_select(0, idx).float() * (scale_m * (1.0 / 127.0))
                s = state["s_q"].index_select(0, idx).float() * (scale_s * (1.0 / 255.0))
                v = s * s

                # Standard AdamW moment update
                m = m.mul(beta1).add(gv, alpha=1.0 - beta1)
                v = v.mul(beta2).addcmul(gv, gv, value=1.0 - beta2)
                s_new = v.sqrt()

                # Per-row exact bias correction
                step_f = step_r.float().unsqueeze(-1)
                bc1 = 1.0 - (beta1 ** step_f)
                bc2 = 1.0 - (beta2 ** step_f)
                denom = (s_new / bc2.sqrt()) + eps
                update = (m / bc1) / denom

                # Lazy decoupled weight decay + Adam step on touched FP32 rows
                w = p.data.index_select(0, idx).float()
                if wd > 0.0:
                    w.mul_(1.0 - lr * wd)
                w.add_(update, alpha=-lr)
                p.data.index_copy_(0, idx, w.to(p.dtype))

                # Requantize only touched rows with FP32 scales
                new_scale_m = m.abs().amax(dim=-1)
                new_m_q = torch.round((m / new_scale_m.clamp_min(1e-38).unsqueeze(-1)) * 127.0).clamp(-127.0, 127.0).to(torch.int8)

                new_scale_s = s_new.amax(dim=-1)
                new_s_q = torch.round((s_new / new_scale_s.clamp_min(1e-38).unsqueeze(-1)) * 255.0).clamp(0.0, 255.0).to(torch.uint8)

                state["m_q"].index_copy_(0, idx, new_m_q)
                state["scale_m"].index_copy_(0, idx, new_scale_m)
                state["s_q"].index_copy_(0, idx, new_s_q)
                state["scale_s"].index_copy_(0, idx, new_scale_s)

        return loss

    def clear_stashed_grads(self) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                if hasattr(p, "_coalesced_grad"):
                    delattr(p, "_coalesced_grad")

    def load_state_dict(self, state_dict: dict) -> None:
        """Preserve int8/uint8/int32/fp32 dtypes (PyTorch Optimizer.load_state_dict casts to fp32!)."""
        groups = self.param_groups
        saved_groups = state_dict["param_groups"]
        if len(groups) != len(saved_groups):
            raise ValueError("SparseInt8AdamW param_groups length mismatch")
        id_map: dict[int, nn.Parameter] = {}
        for g, sg in zip(groups, saved_groups):
            if len(g["params"]) != len(sg["params"]):
                raise ValueError("SparseInt8AdamW parameter count mismatch")
            for k, v in sg.items():
                if k != "params":
                    g[k] = v
            for p, old_id in zip(g["params"], sg["params"]):
                id_map[old_id] = p

        expected_dtypes = {
            "m_q": torch.int8,
            "scale_m": torch.float32,
            "s_q": torch.uint8,
            "scale_s": torch.float32,
            "step": torch.int32,
        }
        self.state.clear()
        for old_id, st in state_dict["state"].items():
            p = id_map[old_id]
            self.state[p] = {
                k: v.to(device=p.device, dtype=expected_dtypes.get(k, v.dtype)).clone()
                if torch.is_tensor(v)
                else v
                for k, v in st.items()
            }


def build_optimizers(
    model: nn.Module,
    lr: float = 3e-4,
    table_lr_multiplier: float = 5.0,
    weight_decay: float = 0.1,
    table_weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> tuple[torch.optim.AdamW, SparseInt8AdamW | None]:
    """Create separate dense FP32 AdamW and GPU SparseInt8AdamW optimizers."""
    dense_params, sparse_params = model.dense_and_sparse_parameters()
    decay, no_decay = [], []
    for p in dense_params:
        (decay if p.ndim >= 2 else no_decay).append(p)

    dense_opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=betas,
        eps=eps,
        foreach=False,
    )
    table_opt = (
        SparseInt8AdamW(
            sparse_params,
            lr=lr * table_lr_multiplier,
            betas=betas,
            eps=eps,
            weight_decay=table_weight_decay,
            max_row_grad_norm=1.0,
        )
        if sparse_params
        else None
    )
    return dense_opt, table_opt


class DualOptimizerStepper:
    """Synchronizes FP16 GradScaler across dense AdamW and SparseInt8AdamW.

    NEVER passes SparseInt8AdamW into scaler.unscale_() or scaler.step().
    Instead, unscales coalesced sparse .values() manually by 1 / scaler.get_scale(),
    verifies finiteness of BOTH dense and sparse grads, and either steps both or
    skips both atomically (clamping backoff to >= min_scale).
    """

    def __init__(
        self,
        dense_opt: torch.optim.AdamW,
        table_opt: SparseInt8AdamW | None,
        amp_enabled: bool = True,
        device_type: str = "cuda",
        max_dense_grad_norm: float = 1.0,
        init_scale: float = 2.0**14,
        min_scale: float = 1.0,
    ):
        self.dense_opt = dense_opt
        self.table_opt = table_opt
        self.amp_enabled = amp_enabled
        self.max_dense_grad_norm = max_dense_grad_norm
        self.min_scale = float(min_scale)
        self.scaler = torch.amp.GradScaler(device_type, enabled=amp_enabled, init_scale=init_scale)

    def scale_loss(self, loss: torch.Tensor) -> torch.Tensor:
        return self.scaler.scale(loss)

    def zero_grad(self) -> None:
        self.dense_opt.zero_grad(set_to_none=True)
        if self.table_opt is not None:
            self.table_opt.clear_stashed_grads()
            self.table_opt.zero_grad(set_to_none=True)

    @torch.no_grad()
    def coalesce_sparse_grads(self) -> None:
        """Coalesce accumulated sparse COO grads between microbatches to prevent VRAM bloat."""
        if self.table_opt is None:
            return
        for g in self.table_opt.param_groups:
            for p in g["params"]:
                if p.grad is not None and p.grad.is_sparse and not p.grad.is_coalesced():
                    p.grad = p.grad.coalesce()

    def set_lr(self, dense_lr: float, table_lr_multiplier: float = 5.0) -> None:
        for group in self.dense_opt.param_groups:
            group["lr"] = dense_lr
        if self.table_opt is not None:
            for group in self.table_opt.param_groups:
                group["lr"] = dense_lr * table_lr_multiplier

    def _dense_params(self) -> list[nn.Parameter]:
        return [p for g in self.dense_opt.param_groups for p in g["params"] if p.grad is not None]

    def step(self) -> dict[str, float | bool]:
        if not self.amp_enabled:
            dense_params = self._dense_params()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(dense_params, self.max_dense_grad_norm).item()) if dense_params else 0.0
            dense_finite = math.isfinite(grad_norm)
            sparse_finite = True
            if self.table_opt is not None:
                for g in self.table_opt.param_groups:
                    for p in g["params"]:
                        if p.grad is not None:
                            cg = p.grad.coalesce()
                            if not bool(torch.isfinite(cg.values()).all().item()):
                                sparse_finite = False
                            p._coalesced_grad = cg
            if dense_finite and sparse_finite:
                self.dense_opt.step()
                if self.table_opt is not None:
                    self.table_opt.step()
                stepped = True
            else:
                stepped = False
            if self.table_opt is not None:
                self.table_opt.clear_stashed_grads()
            return {"stepped": stepped, "grad_norm": grad_norm, "scale": 1.0, "sparse_finite": sparse_finite}

        # 1. Unscale DENSE optimizer via GradScaler (never pass sparse optimizer here)
        self.scaler.unscale_(self.dense_opt)
        current_scale = float(self.scaler.get_scale())
        inv_scale = 1.0 / current_scale

        # 2. Manually coalesce & unscale SPARSE .values() directly
        sparse_finite = True
        if self.table_opt is not None:
            for g in self.table_opt.param_groups:
                for p in g["params"]:
                    if p.grad is not None:
                        cg = p.grad.coalesce()
                        vals = cg.values()
                        vals.mul_(inv_scale)
                        if not bool(torch.isfinite(vals).all().item()):
                            sparse_finite = False
                        p._coalesced_grad = cg

        # 3. Check dense finiteness & clip dense gradients
        dense_params = self._dense_params()
        grad_norm_t = torch.nn.utils.clip_grad_norm_(dense_params, self.max_dense_grad_norm) if dense_params else torch.tensor(0.0)
        grad_norm = float(grad_norm_t.item())
        dense_finite = math.isfinite(grad_norm)

        # 4. Atomic decision: step BOTH or skip BOTH
        if dense_finite and sparse_finite:
            self.scaler.step(self.dense_opt)
            if self.table_opt is not None:
                self.table_opt.step()
            self.scaler.update()
            stepped = True
        else:
            # Skip both optimizers and back off scale with safety floor >= min_scale
            next_scale = max(self.min_scale, current_scale * 0.5)
            self.scaler.update(new_scale=next_scale)
            stepped = False

        if self.table_opt is not None:
            self.table_opt.clear_stashed_grads()

        return {
            "stepped": stepped,
            "grad_norm": grad_norm,
            "scale": float(self.scaler.get_scale()),
            "dense_finite": dense_finite,
            "sparse_finite": sparse_finite,
        }

    def state_dict(self) -> dict:
        return {
            "dense_opt": self.dense_opt.state_dict(),
            "table_opt": self.table_opt.state_dict() if self.table_opt is not None else None,
            "scaler": self.scaler.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        self.dense_opt.load_state_dict(state["dense_opt"])
        if self.table_opt is not None and state.get("table_opt") is not None:
            self.table_opt.load_state_dict(state["table_opt"])
        if state.get("scaler") is not None:
            self.scaler.load_state_dict(state["scaler"])


import math  # noqa: E402
