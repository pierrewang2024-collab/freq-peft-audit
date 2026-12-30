#!/usr/bin/env bash
# ============================================================================
# Create an isolated peft>=0.17 environment for WaveFT
#
# ---------------------------------------------------------------------------
# Why not simply pip install -U peft (important)
# ---------------------------------------------------------------------------
# The system environment has peft 0.13.2, and all finished results reported in the paper were produced with it:
# - the WebNLG main table (Fisher/Vanilla/RandomUniform)
# - the 98K parameter-matched matrix (including LoRA r1 = 36.287±0.256 BLEU)
# - the NLU matrix (lora / dora / full_ft / vanilla_fourierft / heufouft x3)
# - the E2E three-method x 3-seed runs
# The lora / dora / adalora / vera baselines run directly on production peft.
# Upgrading peft globally from 0.13.2 to 0.18.1 would change the code paths of these baselines and might make the existing numbers unreproducible,
# which would break comparability with the new methods, an unacceptable risk (unfair comparison is exactly what we criticize in existing frequency-domain papers).
#
# ---------------------------------------------------------------------------
# Why peft 0.18.1
# ---------------------------------------------------------------------------
# * WaveFT was introduced in peft v0.18.0; 0.17.0 has no WaveFTConfig;
# * transformers v5 is supported by peft only from v0.18.0 (officially stated;
#     "Transformers v5 will be incompatible with PEFT < 0.18.0"）：
# the top-level `from transformers import HybridCache` in peft_model.py of
# peft <= 0.17.x raises an ImportError under transformers 5.x (HybridCache was removed in the v5 cache refactor));
# * v0.18.1 is a patch release that fixes further transformers-v5 corner cases.
# So 0.18.1 is the lowest version that contains WaveFT and is compatible with transformers 5, which keeps the implementation
# closest to the state it was in when the WaveFT paper was validated. It was verified statically that in 0.18.1 the
# top-level imports of peft_model.py do not include HybridCache (only local imports inside the Gemma2/3 branches,
# which are not triggered for GPT-2/RoBERTa), and that the n_frequency/scaling/
# wavelet_family/random_loc_seed/fan_in_fan_out fields of WaveFTConfig match baselines/waveft.py.
#
# Therefore: a separate venv for WaveFT only, created with --system-site-packages so that it inherits the system
# torch / torch_npu / transformers / datasets / accelerate (nothing is reinstalled or changed),
# and peft is overridden to 0.18.1 only inside that venv. All other methods keep running on the system peft 0.13.2.
# The paper states this explicitly: WaveFT uses the official PEFT 0.18.1 implementation, the other peft-based baselines use 0.13.2.
#
# Usage (run once on the training machine; if an old venv with 0.17.0 exists, delete it and rebuild):
#     rm -rf .venv_waveft && bash scripts/setup_waveft_env.sh
# On success the WAVEFT_PYTHON path to use in the launch scripts is printed.
# ============================================================================
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

SYS_PYTHON=${SYS_PYTHON:-/usr/local/bin/python}
VENV_DIR=${VENV_DIR:-$ROOT/.venv_waveft}
WHEEL=$ROOT/vendor/wheels/peft-0.18.1-py3-none-any.whl

echo "===== WaveFT isolated environment ====="
echo "[info] system python : $SYS_PYTHON"
echo "[info] venv target   : $VENV_DIR"
echo "[info] peft wheel  : $WHEEL"
echo

if [ ! -f "$WHEEL" ]; then
  echo "[error] wheel not found: $WHEEL"
  echo "[error] it should be available in the shared directory; if missing, download it online:"
  echo "        pip download 'peft==0.18.1' --no-deps -d vendor/wheels"
  exit 1
fi

# An old venv (with 0.17.0, whose WaveFT is missing and whose imports are broken) is discarded and rebuilt,
# to avoid a half-updated state. Detection: rebuild whenever the peft version inside the venv is not 0.18.1.
if [ -d "$VENV_DIR" ]; then
  VPY_OLD="$VENV_DIR/bin/python"
  if [ -x "$VPY_OLD" ]; then
    OLD_VER=$("$VPY_OLD" -c "import peft;print(peft.__version__)" 2>/dev/null || echo "broken")
    if [ "$OLD_VER" != "0.18.1" ]; then
      echo "[step] an old venv (peft=${OLD_VER}) differs from the target 0.18.1 -> deleting and rebuilding"
      rm -rf "$VENV_DIR"
    else
      echo "[info] the venv exists with peft==0.18.1; skipping (rm -rf it manually to force a rebuild)"
    fi
  fi
fi

if [ ! -d "$VENV_DIR" ]; then
  echo "[step] creating the venv (--system-site-packages inherits torch/torch_npu/transformers)"
  "$SYS_PYTHON" -m venv --system-site-packages "$VENV_DIR"
fi

VPY="$VENV_DIR/bin/python"
echo "[step] installing peft 0.18.1 offline inside the venv (--no-deps, other packages untouched)"
"$VPY" -m pip install --no-deps --no-index "$WHEEL"

echo
echo "===== Verification ====="
"$VPY" - <<'PY'
import sys
print("[verify] python      :", sys.executable)
import torch, transformers, datasets
print("[verify] torch       :", torch.__version__)
try:
    import torch_npu
    print("[verify] torch_npu   : OK, npu available =", torch.npu.is_available())
except ImportError:
    print("[verify] torch_npu   : not inherited; the venv may lack --system-site-packages")
print("[verify] transformers:", transformers.__version__)
print("[verify] datasets    :", datasets.__version__)
import peft
print("[verify] peft        :", peft.__version__)
ok = hasattr(peft, "WaveFTConfig")
print("[verify] WaveFTConfig:", "OK" if ok else "!!! MISSING")
if not ok:
    sys.exit(1)
# Make sure the system peft is untouched
PY

echo
echo "[step] verifying that the system peft is unchanged (should still be 0.13.2)"
"$SYS_PYTHON" -c "import peft; print('[verify] system peft :', peft.__version__)"

echo
echo "===== Done ====="
echo "Use it in the launch scripts like this (LoCA etc. still use the system python; only WaveFT uses it):"
echo "    export WAVEFT_PYTHON=$VPY"
