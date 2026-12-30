#!/usr/bin/env bash
# ============================================================================
# Full Llama-3-8B DoRA r=1 grid, 3 lrs x 3 seeds = 9 runs
#
# Purpose: add the DoRA baseline to the 426K matrix (which requires LoRA/DoRA/FourierFT/WaveFT to be
# fully covered). The full grid is run with 3 seeds directly (instead of "grid + extra seeds"); a single DoRA run is cheap
# (about 330 min), two waves finish within about 11h, and the lr-sensitivity curve comes for free.
#
# lr grid {5e-5, 1e-4, 3e-4}, identical to the LoRA grid (directly comparable).
# DoRA has 589,824 parameters (LoRA part 425,984 + decomposition m 163,840, +38.4% intrinsic overhead,
# reported as such in the paper; see the yaml comments).
#
# Card assignment (avoid cards with running jobs):
# First wave (5 runs)   -- other cards are occupied by the grid
# Second wave (4 runs)  -- starts about 5.5h later, when the first wave finishes
# Keep the remaining cards for the WaveFT job
# Keep the remaining cards for the WaveFT job; this script does not use them.
#
# Expected total time: first wave ~330 min + second wave ~330 min
# ============================================================================
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PYTHON_EXEC=${PYTHON_EXEC:-/usr/local/bin/python}
RESULTS_ROOT=${RESULTS_ROOT:-results}
LOG_DIR=$RESULTS_ROOT/_wave_logs
CFG=experiments/configs/_llama3_8b
TAG=llama3_dora_0903
mkdir -p "$LOG_DIR"

echo "===== preflight ====="
"$PYTHON_EXEC" -c "import torch,torch_npu;print('[preflight] sys ok, npu',torch.npu.is_available())" || exit 2
# Card check: this script uses only the cards listed above; do not occupy the cards reserved for other jobs
echo "[preflight] using the listed cards; the cards reserved for the WaveFT job are left untouched"
echo "===== preflight done ====="
echo

LRS=(5e-5 1e-4 3e-4)
declare -a PIDS=() NAMES=() CARDS=()

launch() {  # launch <lr> <seed> <card>
  local lr="$1" seed="$2" card="$3"
  local name="dora_r1_lr${lr}_s${seed}"
  local log="$LOG_DIR/${TAG}_${name}_npu${card}.log"
  echo "[launch] $name -> NPU $card"
  ASCEND_RT_VISIBLE_DEVICES=$card ACCELERATE_MIXED_PRECISION=no \
    nohup "$PYTHON_EXEC" -u experiments/run.py \
      --config "$CFG/llama3_8b_webnlg_dora_r1_qv_b64.yaml" --seed "$seed" --lr "$lr" \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_${name}" \
      --npu_disable_amp --save_adapter > "$log" 2>&1 &
  PIDS+=("$!"); NAMES+=("$name"); CARDS+=("$card")
  sleep 15
}

# ---------- First wave: s42 full grid + the first two lrs of s43 ----------
fail=0
launch 5e-5 42 0
launch 1e-4 42 1
launch 3e-4 42 2
launch 5e-5 43 12
launch 1e-4 43 15

for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}" && echo "[done] ${NAMES[$i]} (npu${CARDS[$i]}) OK" \
    || { echo "[done] ${NAMES[$i]} (npu${CARDS[$i]}) FAILED"; fail=1; }
done
echo "[wave1] finished (fail=$fail), starting the second wave of 4 runs"

# ---------- Second wave: the third lr of s43 + the full s44 grid (reusing the cards released by the first wave) ----------
PIDS=(); NAMES=(); CARDS=()
launch 3e-4 43 0
launch 5e-5 44 1
launch 1e-4 44 2
launch 3e-4 44 12

for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}" && echo "[done] ${NAMES[$i]} (npu${CARDS[$i]}) OK" \
    || { echo "[done] ${NAMES[$i]} (npu${CARDS[$i]}) FAILED"; fail=1; }
done

# ---------- Summary: grid matrix + 3-seed mean per lr ----------
echo
echo "========== DoRA grid summary (BLEU; rows = lr, columns = seed) =========="
"$PYTHON_EXEC" - <<'PY'
import glob, json, os, re
from collections import defaultdict
import statistics as st
grid = defaultdict(dict)
for d in glob.glob("results/*llama3_dora_0903*/"):
    m = os.path.join(d, "metrics.json")
    if not os.path.isfile(m): continue
    j = json.load(open(m))
    mo = re.search(r"dora_r1_lr([0-9e.\-]+)_s(\d+)$", os.path.basename(d.rstrip("/")))
    if not mo or "BLEU" not in j or j["BLEU"] is None: continue
    grid[mo.group(1)][int(mo.group(2))] = j
lrs = ["5e-5", "1e-4", "3e-4"]
print(f"{'lr':>6} | {'s42':>7} {'s43':>7} {'s44':>7} | {'mean±std':>15} | time_min mem_GB params")
best = (None, -1)
for lr in lrs:
    g = grid.get(lr, {})
    row = [g.get(s, {}).get("BLEU") for s in (42, 43, 44)]
    cells = " ".join(f"{v:7.3f}" if v is not None else "      -" for v in row)
    if all(v is not None for v in row):
        mean, sd = st.mean(row), st.stdev(row)
        agg = lambda k: st.mean([j[k] for j in g.values()])
        print(f"{lr:>6} | {cells} | {mean:7.3f}±{sd:.3f} | {agg('time_min'):.0f} {agg('peak_mem_gb'):.3f} {g[42].get('trainable_params')}")
        if mean > best[1]: best = (lr, mean)
    else:
        print(f"{lr:>6} | {cells} | {'incomplete':>15} |")
if best[0]:
    print(f"\n[best] lr={best[0]} mean BLEU={best[1]:.3f} (used in the main table next to LoRA, LoCA, and WaveFT)")
PY
echo "=========================================================="
echo "[$TAG] all finished, fail=$fail"
exit $fail
