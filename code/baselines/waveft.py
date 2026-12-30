# ============================================================================
# File: baselines/waveft.py
# Purpose: WaveFT baseline (Wavelet Fine-Tuning, a sparse wavelet-domain parameterization)
#
# ---------------------------------------------------------------------------
# Why WaveFT is included (its role in this project)
# ---------------------------------------------------------------------------
# This project asks whether frequency-domain fine-tuning actually helps (better than LoRA at the same parameter budget, at no extra cost).
# The existing methods cover the DFT family (FourierFT / HeuFouFT / RandomUniform / GaussianBandpass)
# and the DCT family (LoCA with learned locations, FouRA with low-rank projections), but the wavelet family (DWT) was missing.
# WaveFT parameterizes ΔW with sparse discrete-wavelet coefficients and thus forms, together with FourierFT, a pair of "sparse-coefficient
# updates that differ only in the transform basis (DWT vs. DFT)", the cleanest comparison: if the two perform similarly, the choice of the specific orthogonal
# basis is not the key variable, which further supports the claim that it is the frequency-domain parameterization itself, rather than one particular transform, that brings (or does not bring) gains;
# if they differ significantly, the choice of basis is the real degree of freedom. Either outcome is informative.
#
# ---------------------------------------------------------------------------
# Implementation: prefer the official HuggingFace PEFT implementation
# ---------------------------------------------------------------------------
# WaveFT is integrated in PEFT (`peft.WaveFTConfig` / `peft.WaveFTModel`). This adapter
# calls the official implementation instead of rewriting it, for two reasons: (1) reproducibility: "we use the official PEFT implementation"
# is much stronger than "we re-implemented it from the paper's equations"; (2) like the LoRA/DoRA/VeRA baselines in this repository it goes through production
# peft, so the implementation style is consistent and the comparison fairer (no bias from our own implementation).
# If the installed peft is too old to contain WaveFT, this file raises a clear error with upgrade instructions
# and does NOT fall back silently to a re-implementation (which would make the "official implementation" claim untrue).
#
# ---------------------------------------------------------------------------
# Hyperparameters and known risks (please read)
# ---------------------------------------------------------------------------
# * n_frequency: number of retained wavelet coefficients, with the same semantics as in FourierFT,
# i.e. the number of trainable coefficients per target matrix, so parameter budgets can be aligned directly (this is what makes WaveFT
# easier to compare fairly than LoCA: its coefficient locations are not trainable and add no coordinate parameters).
# * scaling: the official default is 25 (much smaller than the 150-300 commonly used for FourierFT).
# * wavelet_family: default 'db1' (= Haar).
# * Known risk: the original WaveFT paper mainly evaluates on SDXL text-to-image generation and reports no reference
# numbers or recommended hyperparameters on language tasks (GLUE / WebNLG). Its lr and scaling must therefore
# be searched here, and to keep the comparison fair it must receive the same tuning budget as the other methods,
# with the grid ranges of all methods stated explicitly in the paper (to avoid "our method tuned, the baselines at defaults",
# precisely the problem we criticize in existing frequency-domain papers).
#
# Input: model, cfg (method_hyperparams section)
# Output: (wrapped_model, meta)
#
# Version: v4.0 (2026-08-27: integrated for the audit of whether frequency-domain methods actually help)
# ============================================================================
"""WaveFT baseline adapter (uses the official HuggingFace PEFT implementation)."""
from __future__ import annotations

from typing import Any, Dict

_UPGRADE_MSG = """\
[WaveFT] The installed peft does not contain the WaveFT implementation (peft.WaveFTConfig is missing).
WaveFT was introduced in PEFT v0.18.0, and transformers v5 requires peft>=0.18.1
(with <=0.17.x the top-level `from transformers import HybridCache` raises
an ImportError under transformers 5.x). Install it in the isolated environment described in the repository README (leaving the system peft untouched):

    bash scripts/setup_waveft_env.sh  # Install peft>=0.18.1 from PyPI into an isolated virtual environment (leaving the system peft untouched)
    export WAVEFT_PYTHON=$PWD/.venv_waveft/bin/python

(This adapter deliberately does not fall back to a re-implementation: the statement "uses the official PEFT implementation" is part of
the reproducibility of this method, and silently switching to a re-implementation would make it untrue.)
Detected peft version: {version}
"""


def _load_waveft_symbols():
    """Lazily import the WaveFT symbols from peft; raise an error with upgrade instructions if they are missing."""
    try:
        import peft  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise ImportError("[WaveFT] peft is not installed; run `pip install -U peft` first") from e

    import peft

    cfg_cls = getattr(peft, "WaveFTConfig", None)
    if cfg_cls is None:
        raise ImportError(_UPGRADE_MSG.format(version=getattr(peft, "__version__", "unknown")))
    from peft import get_peft_model
    return cfg_cls, get_peft_model


def apply(model, cfg):
    """Inject WaveFT into model and return (model, meta)."""
    WaveFTConfig, get_peft_model = _load_waveft_symbols()

    n_frequency = int(cfg.get("n_frequency", 1000))
    scaling = float(cfg.get("scaling", 25.0))
    wavelet_family = str(cfg.get("wavelet_family", "db1"))
    target_modules = list(cfg.get("target_modules", ["c_attn"]))
    random_loc_seed = cfg.get("random_loc_seed", 0)
    task_type = cfg.get("task_type")

    # GPT-2 stores weights with transformers Conv1D ([in, out], transposed), so peft needs
    # fan_in_fan_out=True to handle it; RoBERTa uses standard nn.Linear, so it is False there.
    # Consistent with the LoRA/DoRA handling in this repository: given explicitly in the config, by default inferred from the GPT-2 target names.
    default_fifo = any(t in ("c_attn", "c_proj", "c_fc") or t.endswith(("c_proj", "c_fc"))
                       for t in target_modules)
    fan_in_fan_out = bool(cfg.get("fan_in_fan_out", default_fifo))

    kwargs: Dict[str, Any] = dict(
        n_frequency=n_frequency,
        scaling=scaling,
        target_modules=target_modules,
        fan_in_fan_out=fan_in_fan_out,
        random_loc_seed=random_loc_seed,
    )
    if wavelet_family:
        kwargs["wavelet_family"] = wavelet_family
    # NLU: the classification head must be trainable and saved with the adapter (as in the other baselines)
    if task_type == "seq_cls":
        kwargs["modules_to_save"] = cfg.get("modules_to_save",
                                            ["classifier", "score", "qa_outputs"])
        kwargs["task_type"] = "SEQ_CLS"

    # Minor peft versions differ slightly in the field names of WaveFTConfig (e.g. whether
    # wavelet_family / random_loc_seed exist). Unsupported keywords are dropped one by one
    # so that construction succeeds on several peft versions; the configuration that actually takes effect is printed for reference.
    while True:
        try:
            wcfg = WaveFTConfig(**kwargs)
            break
        except TypeError as e:
            msg = str(e)
            dropped = None
            for k in list(kwargs.keys()):
                if k in msg and k not in ("n_frequency", "target_modules"):
                    kwargs.pop(k)
                    dropped = k
                    break
            if dropped is None:
                raise
            print(f"  [WaveFT] WARN: this peft version does not accept the argument '{dropped}'; dropped and retried")

    pm = get_peft_model(model, wcfg)

    n_train = sum(p.numel() for p in pm.parameters() if p.requires_grad)
    print(f"  [WaveFT] n_frequency={n_frequency}  scaling={scaling}  "
          f"wavelet_family={kwargs.get('wavelet_family', 'default')}  "
          f"fan_in_fan_out={fan_in_fan_out}")
    print(f"  [WaveFT] target_modules={target_modules}  trainable={n_train}")
    print(f"  [WaveFT] effective config keys={sorted(kwargs.keys())}")

    return pm, {
        "kind": "waveft",
        "trainable_params": int(n_train),
        "hyperparams": dict(cfg),
        "waveft_effective_config": {k: str(v) for k, v in kwargs.items()},
    }
