# ============================================================================
# File: baselines/loca.py
# Purpose: LoCA baseline (Location-Aware Cosine Adaptation, ICLR 2025,
# arXiv:2502.06820, official repository TL-UESTC/LoCA)
#
# ---------------------------------------------------------------------------
# Why a self-contained rewrite instead of importing the official code
# ---------------------------------------------------------------------------
# The official repository cannot be used directly here, for two reasons:
# 1. The vendored copy of its config file contains an
# unterminated string literal (truncated when the code was copied), so the file cannot be imported;
# 2. The official implementation depends on its forked PEFT, i.e. on the `PeftType.LOCA` enum and the `BaseTuner` class hierarchy.
# Production PEFT has no such enum, and vendoring the whole fork would pollute the peft namespace
# and break the LoRA/DoRA/VeRA baselines of this repository, which are built on production PEFT.
# This file therefore rewrites the algorithm of the official `layer.py` + `dct_utils.py` line by line as a standalone injection layer,
# without inheriting from peft's BaseTuner, in the same style as vanilla_fourierft.py.
# Each key step below is annotated with its counterpart in the official source.
#
# ---------------------------------------------------------------------------
# LoCA algorithm (following the official layer.py)
# ---------------------------------------------------------------------------
# * DeltaW = scale · iDCT2D(spectrum @ locations): the weight update is represented by n_frequency sparse
# coefficients in the 2D discrete cosine domain and transformed back to weight space. It differs from FourierFT in the basis (DCT, real
# and shift-equivariant, instead of DFT) and in that the frequency locations are learnable continuous variables rather than fixed random samples.
# * Trainable quantities = spectrum (n_frequency) + spectrum_indices (2 × n_frequency).
# The location parameters are stored as continuous values in [0,1], clipped to [0, 0.999] in the forward pass, then mapped linearly to the
# (out_features-1, in_features-1) grid and rounded to integer indices (official spectrum_to_para).
# * The location gradient is approximated by finite differences in a custom autograd function (official IdctWithIndexGrad):
# grad_loc ≈ 1/2 · spectrum · (K[i+1,j] - K[i-1,j]) with K = DCT2D(grad_output),
# clamped to [-1,1] for stable training.
# * Alternating optimization: with a period of 30 steps, the spectrum is trained when cycle_position==0 and the locations when cycle_position==10;
# once global_iter reaches learn_location_iter the locations are frozen for good and only the spectrum is trained.
#
# ---------------------------------------------------------------------------
# Parameter-budget accounting (essential for this project; please read)
# ---------------------------------------------------------------------------
# LoCA has 3 × n_frequency trainable parameters (1 coefficient + 2 coordinates), whereas FourierFT has only
# n_frequency (its frequency locations are generated deterministically from random_loc_seed and are neither trainable nor counted).
# Hence "the same n_frequency" does not mean "the same parameter budget". This repository offers two configurations:
# (a) spectrum-matched: n_frequency equals that of FourierFT (three times as many trainable parameters in total), the lenient accounting
# common in frequency-domain papers;
# (b) trainable-matched: 3 × n_frequency × n_matrices ≈ 98,304, the same number of trainable parameters as LoRA r=1 and
# Fisher-FourierFT, the strict comparison required by this project.
# Both are run and reported side by side in the paper.
#
# Note: because the alternating optimization rewrites requires_grad during training, the location parameters are frozen
# at the end of training, and summing requires_grad at that moment would miss two thirds of the trainable parameters.
# This adapter therefore returns trainable_params_authoritative=True in meta,
# and experiments/run.py then does not overwrite that field with the end-of-training snapshot.
#
# Input: model (both GPT-2 Conv1D and RoBERTa nn.Linear are supported), cfg (method_hyperparams section)
# Output: (wrapped_model, meta)
#
# Version: v4.0 (2026-08-27: real integration for the audit of whether frequency-domain methods actually help)
# ============================================================================
"""LoCA baseline (self-contained rewrite, algorithmically equivalent to the official TL-UESTC/LoCA)."""
from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# DCT utilities (equivalent to the 'default' mode of the official dct_utils.py)
# ---------------------------------------------------------------------------
class _DCTMatrixCache:
    """Cache the orthonormal DCT-II matrix, indexed by (N, device, dtype).

    Equivalent to the official dct_utils.DCTMatrixCache. The matrix is C[i,j] = cos((2j+1)iπ/2N),
    multiplied by sqrt(2/N), with row 0 additionally divided by sqrt(2), giving the orthonormal ('ortho') form.
    """

    def __init__(self) -> None:
        self._cache: Dict[Any, torch.Tensor] = {}

    def get(self, n: int, device, dtype) -> torch.Tensor:
        key = (n, str(device), dtype)
        if key not in self._cache:
            i = torch.arange(n).unsqueeze(1)
            j = torch.arange(n).unsqueeze(0)
            m = torch.cos((2 * j + 1) * i * torch.pi / (2 * n))
            m = m * torch.sqrt(torch.tensor(2.0 / n))
            m[0] = m[0] / torch.sqrt(torch.tensor(2.0))
            self._cache[key] = m.to(device=device, dtype=dtype).detach()
        return self._cache[key]


_DCT_CACHE = _DCTMatrixCache()


def _idct2d_sparse(coefs: torch.Tensor, loc: torch.Tensor, m: int, n: int) -> torch.Tensor:
    """Inverse-transform sparse DCT coefficients back to an (m, n) weight matrix.

    Equivalent to the official ori_idct2d, which builds a sparse matrix and computes C_M^T @ X @ C_N. Here column/row
    selection is used instead, which avoids materializing the (m, n) sparse tensor; it is mathematically equivalent and saves memory.
        Y = (C_M^T[:, rows] * coefs) @ C_N[cols, :]
    Corresponds to the official dct_utils.sparse_idct2d.
    """
    c_m_t = _DCT_CACHE.get(m, coefs.device, coefs.dtype).T
    c_n = _DCT_CACHE.get(n, coefs.device, coefs.dtype)
    return (c_m_t[:, loc[0, :]] * coefs.unsqueeze(0)) @ c_n[loc[1, :], :]


def _dct2d(x: torch.Tensor) -> torch.Tensor:
    """Dense 2D DCT-II (orthonormal), equivalent to the official ori_dct2d."""
    m, n = x.shape
    c_m = _DCT_CACHE.get(m, x.device, x.dtype)
    c_n_t = _DCT_CACHE.get(n, x.device, x.dtype).T
    return c_m @ x @ c_n_t


class _IdctWithIndexGrad(torch.autograd.Function):
    """Sparse iDCT with location gradients (equivalent to the official layer.IdctWithIndexGrad).

    forward: sparse iDCT with the rounded integer indices.
    backward: K = DCT2D(grad_output); the coefficient gradient is the value of K at that location;
              the location gradient is approximated by a central finite difference and clamped to [-1,1] (as in the official code, to prevent
              training divergence caused by jumps of the locations on the discrete grid).
    """

    @staticmethod
    def forward(ctx, updates: torch.Tensor, locations: torch.Tensor, row: int, col: int):
        loc_long = locations.round().long()
        ctx.save_for_backward(torch.tensor([row, col]), loc_long, updates)
        return _idct2d_sparse(updates, loc_long, row, col)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        shape, loc, updates = ctx.saved_tensors
        idx_r, idx_c = loc[0, :], loc[1, :]
        k = _dct2d(grad_output)

        grad_updates = k[idx_r, idx_c].view(-1) if ctx.needs_input_grad[0] else None

        grad_loc = None
        if ctx.needs_input_grad[1]:
            lo_r = torch.where(idx_r > 0, idx_r - 1, torch.zeros_like(idx_r))
            hi_r = torch.where(idx_r < shape[0] - 1, idx_r + 1,
                               torch.full_like(idx_r, int(shape[0]) - 1))
            g_r = (0.5 * updates * (k[hi_r, idx_c] - k[lo_r, idx_c])).clamp(-1, 1)

            lo_c = torch.where(idx_c > 0, idx_c - 1, torch.zeros_like(idx_c))
            hi_c = torch.where(idx_c < shape[1] - 1, idx_c + 1,
                               torch.full_like(idx_c, int(shape[1]) - 1))
            g_c = (0.5 * updates * (k[idx_r, hi_c] - k[idx_r, lo_c])).clamp(-1, 1)
            grad_loc = torch.stack([g_r, g_c], dim=0)

        return grad_updates, grad_loc, None, None


# ---------------------------------------------------------------------------
# LoCA injection layer
# ---------------------------------------------------------------------------
class LoCALinear(nn.Module):
    """Wraps an nn.Linear or a transformers Conv1D and adds LoCA's DCT-domain update.

    Both base layers are supported (GPT-2 uses Conv1D with weights stored as [in, out]; RoBERTa uses
    nn.Linear with weights stored as [out, in]). The internal delta_w is always computed with [out, in] semantics and
    the forward pass is always `x @ delta_w.T`, so the two base layers behave identically.
    """

    def __init__(self, base_layer: nn.Module, *, n_frequency: int, scale: float,
                 learn_location_iter: int, dropout: float = 0.0,
                 loc_init_seed: int | None = None) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.n_frequency = int(n_frequency)
        self.scale = float(scale)
        self.learn_location_iter = int(learn_location_iter)
        self.global_iter = 0

        in_f, out_f = _infer_in_out(base_layer)
        self.in_features, self.out_features = in_f, out_f

        # The spectrum starts from 0 (official init_loca_weights=True), which guarantees an initial ΔW of 0;
        # the locations are initialized uniformly in [0,1] (official nn.init.uniform_).
        gen = None
        if loc_init_seed is not None:
            gen = torch.Generator().manual_seed(int(loc_init_seed))
        self.spectrum = nn.Parameter(torch.zeros(self.n_frequency))
        init_loc = torch.rand(2, self.n_frequency, generator=gen)
        self.spectrum_indices = nn.Parameter(init_loc)

        self.dropout = nn.Dropout(p=dropout) if dropout and dropout > 0 else nn.Identity()

    # -- DeltaW computation ---------------------------------------------------------
    def _delta_w(self) -> torch.Tensor:
        """Corresponds to the official spectrum_to_para + get_delta_weight. Returns [out, in]."""
        loc = torch.clamp(self.spectrum_indices, min=0.0, max=0.999)
        # Map to the row/column grids separately; torch.stack avoids in-place modification of autograd leaves
        # (the official code uses in-place index assignment, which would raise an error on this path that does not inherit from BaseTuner)
        #  "a leaf Variable that requires grad is being used in an in-place operation"）
        loc = torch.stack([loc[0, :] * (self.out_features - 1),
                           loc[1, :] * (self.in_features - 1)], dim=0)
        if self.spectrum_indices.requires_grad:
            dw = _IdctWithIndexGrad.apply(self.spectrum, loc, self.out_features, self.in_features)
        else:
            dw = _idct2d_sparse(self.spectrum, loc.round().long(),
                                self.out_features, self.in_features)
        return dw * self.scale

    # -- Alternating-optimization schedule ----------------------------------------------------
    def _step_alternating_schedule(self) -> None:
        """The requires_grad alternation in the forward pass of the official layer.Linear (30-step period)."""
        if self.global_iter == 0:
            self.spectrum.requires_grad_(True)
            self.spectrum_indices.requires_grad_(False)
        else:
            if self.global_iter < self.learn_location_iter:
                pos = self.global_iter % 30
                if pos == 0:
                    self.spectrum.requires_grad_(True)
                    self.spectrum_indices.requires_grad_(False)
                elif pos == 10:
                    self.spectrum.requires_grad_(False)
                    self.spectrum_indices.requires_grad_(True)
            elif self.global_iter == self.learn_location_iter:
                # End of the location-learning phase: freeze the locations for good and train only the coefficients
                self.spectrum.requires_grad_(True)
                self.spectrum_indices.requires_grad_(False)
        self.global_iter += 1

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if self.training:
            self._step_alternating_schedule()
        prev_dtype = x.dtype
        # Note: the official eval-time merge optimization is not applied. The weight storage of Conv1D and nn.Linear
        # differs by a transpose, so the merge/unmerge paths easily introduce silent transpose errors;
        # computing ΔW on the fly is numerically equivalent and keeps the measured eval wall-clock
        # honest (the inference overhead of the frequency transform is not hidden by a merge trick).
        result = self.base_layer(x, *args, **kwargs)
        result = result + self.dropout(x) @ self._delta_w().T
        return result.to(prev_dtype)

    def __repr__(self) -> str:  # pragma: no cover
        return f"loca.LoCALinear(n_frequency={self.n_frequency}, scale={self.scale})"


def _infer_in_out(layer: nn.Module) -> tuple[int, int]:
    """Return (in_features, out_features); supports both nn.Linear and transformers Conv1D."""
    if isinstance(layer, nn.Linear):
        return layer.in_features, layer.out_features
    w = getattr(layer, "weight", None)
    if w is None or w.dim() != 2:
        raise ValueError(f"[LoCA] unsupported base layer type: {type(layer)}")
    # transformers.pytorch_utils.Conv1D: weight has shape [in_features, nf(out_features)]
    nf = getattr(layer, "nf", None)
    if nf is not None:
        return int(w.shape[0]), int(nf)
    raise ValueError(f"[LoCA] cannot infer in/out features: {type(layer)}")


def _iter_target_modules(model: nn.Module, target_modules: List[str]):
    """Iterate over all leaf modules whose name contains any target_modules substring (same semantics as the other baselines)."""
    for name, module in list(model.named_modules()):
        if not any(t in name for t in target_modules):
            continue
        if isinstance(module, nn.Linear) or hasattr(module, "nf"):
            yield name, module


def _set_submodule(root: nn.Module, dotted: str, new_module: nn.Module) -> None:
    parent_path, _, child = dotted.rpartition(".")
    parent = root.get_submodule(parent_path) if parent_path else root
    setattr(parent, child, new_module)


def apply(model, cfg):
    """Inject LoCA into model and return (model, meta). cfg is the method_hyperparams section of the yaml."""
    n_frequency = int(cfg.get("n_frequency", 1000))
    scale = float(cfg.get("scale", cfg.get("scaling", 1.0)))
    learn_location_iter = int(cfg.get("learn_location_iter", 1000))
    dropout = float(cfg.get("loca_dropout", 0.0))
    target_modules = list(cfg.get("target_modules", ["c_attn"]))
    loc_init_seed = cfg.get("loc_init_seed", cfg.get("random_loc_seed", 0))

    # 1) Freeze all base parameters
    for p in model.parameters():
        p.requires_grad = False

    # 2) Inject the LoCA layers
    targets = list(_iter_target_modules(model, target_modules))
    if not targets:
        raise ValueError(
            f"[LoCA] target_modules={target_modules} did not match any Linear/Conv1D layer; "
            f"for GPT-2 use ['c_attn', 'attn.c_proj', 'mlp.c_fc', 'mlp.c_proj'], "
            f"for RoBERTa use ['query', 'value']."
        )
    for idx, (name, module) in enumerate(targets):
        wrapped = LoCALinear(
            module, n_frequency=n_frequency, scale=scale,
            learn_location_iter=learn_location_iter, dropout=dropout,
            # A different but deterministic location-initialization seed per layer, for reproducibility
            loc_init_seed=None if loc_init_seed is None else int(loc_init_seed) + idx,
        )
        _set_submodule(model, name, wrapped)

    # 3) Trainable-parameter accounting (see "Parameter-budget accounting" at the top of the file)
    n_matrices = len(targets)
    n_spectrum = n_matrices * n_frequency
    n_indices = n_matrices * n_frequency * 2
    n_total = n_spectrum + n_indices

    # 3b) NLU setting: the classification head must stay trainable (as in the other baselines; run.py also has a centralized fallback)
    modules_to_save = cfg.get("modules_to_save")
    if modules_to_save is None and cfg.get("task_type") == "seq_cls":
        modules_to_save = ["classifier", "score", "qa_outputs"]
    n_head = 0
    if modules_to_save:
        for pname, p in model.named_parameters():
            if "original_module" in pname:
                continue
            if any(k in pname for k in modules_to_save):
                p.requires_grad = True
                n_head += p.numel()

    print(f"  [LoCA] injected {n_matrices} layers (target_modules={target_modules})")
    print(f"  [LoCA] n_frequency={n_frequency}  scale={scale}  "
          f"learn_location_iter={learn_location_iter}")
    print(f"  [LoCA] trainable budget: spectrum={n_spectrum} + indices={n_indices} "
          f"= {n_total}" + (f" (+ head {n_head})" if n_head else ""))
    print(f"  [LoCA] NOTE: alternating optimization toggles requires_grad during training; "
          f"end-of-run snapshot would undercount — meta is authoritative.")

    return model, {
        "kind": "loca",
        "trainable_params": int(n_total + n_head),
        # Tell run.py that trainable_params of this method must not be overwritten with the end-of-training requires_grad snapshot
        "trainable_params_authoritative": True,
        "loca_n_matrices": n_matrices,
        "loca_n_spectrum": int(n_spectrum),
        "loca_n_indices": int(n_indices),
        "hyperparams": dict(cfg),
    }
