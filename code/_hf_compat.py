# ============================================================================
# File: code/_hf_compat.py
# Purpose: compatibility patch. With huggingface_hub (0.24+) combined with datasets 2.21,
# HfFileSystem.open(..., 'r', encoding='utf-8') returns an uncompressed gzip
# binary stream, and datasets/load.py raises UnicodeDecodeError.
# apply_hf_compat() installs a monkey-patch at import time so that legacy dataset
# scripts (e2e_nlg / dart / web_nlg) can still be downloaded.
# Usage:
#       from _hf_compat import apply_hf_compat
# apply_hf_compat()         # must be called before `from datasets import ...`
#       from datasets import load_dataset
# Upstream dependency: huggingface_hub
# Downstream users: code/data_loaders.py, scripts/prefetch_models_and_datasets.py
# Version: v2.4.2 (fix HfFileSystem.open decoding bug)
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
"""HF compatibility patch: fixes a decoding bug for script-based datasets with newer hub versions."""
from __future__ import annotations

import gzip
import io


_PATCHED = False


def apply_hf_compat():
    """Monkey-patch: make HfFileSystem.open('r') gunzip and decode utf-8 automatically."""
    global _PATCHED
    if _PATCHED:
        return
    try:
        import huggingface_hub
        HF = huggingface_hub.HfFileSystem
    except Exception:
        return
    _orig_open = HF.open

    def _safe_open(self, path, mode="r", **kw):
        # Only text mode is intercepted; binary mode uses the original path
        if "b" not in mode and "r" in mode:
            kw_no_encoding = {k: v for k, v in kw.items() if k != "encoding"}
            try:
                with _orig_open(self, path, mode="rb", **kw_no_encoding) as f:
                    data = f.read()
                if data[:2] == b"\x1f\x8b":  # gzip magic
                    data = gzip.decompress(data)
                try:
                    text = data.decode("utf-8")
                except UnicodeDecodeError:
                    text = data.decode("utf-8", errors="replace")
                return io.StringIO(text)
            except Exception:
                # Fallback: return to the original interface
                return _orig_open(self, path, mode=mode, **kw)
        return _orig_open(self, path, mode=mode, **kw)

    HF.open = _safe_open
    _PATCHED = True
