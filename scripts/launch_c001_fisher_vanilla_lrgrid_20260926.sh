#!/usr/bin/env bash
# ============================================================================
# Supplementary experiment: learning-rate grid for Fisher/Vanilla-98K (GPT-2 WebNLG)
#
# Purpose:
# Fisher/Vanilla previously used only the protocol-fixed lr=1e-2 (to isolate the "selection rule" factor
# and stay comparable with the main table and the budget curves), whereas LoRA/WaveFT/DoRA all had a 3-point grid.
# This script gives Fisher and Vanilla the same 3-point log grid
# {3e-3, 1e-2 (already available), 3e-2}, to test whether the gap of frequency-domain methods behind LoRA is an
# artifact of an unequal tuning budget.
#
# Speed-up with 16 idle cards: 12 runs in full parallel, one per card; wall-clock about the length of one run, ~100 min.
# (The first version used 3 cards x 4 sequential runs, about 7h; one GPT-2 WebNLG run of 10 epochs takes about 90-100 min,
# and the peak memory of Fisher-98K is about 44.7GB < 64GB per card, so one run per card is safe.)
#
# How to launch:
#   CARDS="0 1 2 3 4 5 6 7 8 9 10 11" nohup bash scripts/launch_c001_fisher_vanilla_lrgrid_20260926.sh \
#     > results/_wave_logs/c001_lrgrid_launcher.log 2>&1 & disown
#
# Log tracking:
# tail -f results/_wave_logs/c001_lrgrid_launcher.log                 # driver
# grep -H "DONE in\|Traceback" results/_wave_logs/c001_lrgrid_*.log   # finished / errors
# ls -d results/*C001_LRGRID*/metrics.json 2>/dev/null | wc -l        # number finished (target 12)
# ============================================================================
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PYTHON_EXEC=${PYTHON_EXEC:-/usr/local/bin/python}
RESULTS_ROOT=${RESULTS_ROOT:-results}
LOG_DIR=$RESULTS_ROOT/_wave_logs
CFG=experiments/configs/_gaussian_es
TAG=C001_LRGRID
CARDS=(${CARDS:-0 1 2 3 4 5 6 7 8 9 10 11})
mkdir -p "$LOG_DIR"

echo "===== preflight ====="
"$PYTHON_EXEC" -c "import torch,torch_npu;print('[preflight] sys ok, npu',torch.npu.is_available())" || exit 2
echo "[preflight] ${#CARDS[@]} cards: ${CARDS[*]}"
if [ "${#CARDS[@]}" -lt 12 ]; then
  echo "[warn] number of cards ${#CARDS[@]} < 12: cards will be reused serially; wall-clock about ceil(12/cards)x100min"
fi
echo "===== preflight done ====="
echo

# Task queue: 12 runs (method, lr, seed); the 3 seeds at lr=1e-2 already exist and are not rerun
JOBS=()
for lr in 3e-3 3e-2; do
  for seed in 42 43 44; do
    JOBS+=("fisher:${lr}:${seed}")
    JOBS+=("vanilla:${lr}:${seed}")
  done
done
echo "[plan] ${#JOBS[@]} runs queued"

run_one() {  # run_one <job> <card>
  local job="$1" card="$2"
  local method="${job%%:*}" rest="${job#*:}"
  local lr="${rest%%:*}" seed="${rest##*:}"
  local cfg name log
  case "$method" in
    fisher)  cfg="$CFG/gpt2_medium_webnlg_fisher_topk_98k_b64.yaml" ;;
    vanilla) cfg="$CFG/gpt2_medium_webnlg_vanilla_98k_b64.yaml" ;;
  esac
  name="${method}_lr${lr}_s${seed}"
  log="$LOG_DIR/${TAG}_${name}_npu${card}.log"
  echo "[launch] $name -> NPU $card"
  ASCEND_RT_VISIBLE_DEVICES=$card ACCELERATE_MIXED_PRECISION=no \
    "$PYTHON_EXEC" -u experiments/run.py \
      --config "$cfg" --seed "$seed" --lr "$lr" \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_${name}" \
      --npu_disable_amp --save_adapter > "$log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ] && grep -q "DONE in" "$log"; then
    echo "[done] $name OK"
  else
    echo "[FAIL] $name rc=$rc -- see the log: $log"
  fi
  return $rc
}

# One run per card in full parallel; with fewer cards, runs queue serially on the same card
PIDS=()
for i in "${!JOBS[@]}"; do
  card=${CARDS[$((i % ${#CARDS[@]}))]}
  (
    # Several tasks on the same card start staggered (sleep until the previous task releases its memory)
    if [ "$i" -ge "${#CARDS[@]}" ]; then sleep 5400; fi
    run_one "${JOBS[$i]}" "$card"
  ) &
  PIDS+=("$!")
  sleep 8  # Stagger the model loading to avoid short I/O and memory spikes
done

fail=0
for p in "${PIDS[@]}"; do wait "$p" || fail=1; done

echo
echo "========== grid summary (12 runs expected) =========="
"$PYTHON_EXEC" - <<'PY'
import glob, json, os, re
import statistics as st
from collections import defaultdict
rows = defaultdict(dict)
for d in glob.glob("results/*C001_LRGRID*/"):
    m = os.path.join(d, "metrics.json")
    if not os.path.isfile(m):
        continue
    j = json.load(open(m))
    mo = re.search(r"(fisher|vanilla)_lr([\de.-]+)_s(\d+)$", os.path.basename(d.rstrip("/")))
    if mo and j.get("BLEU") is not None:
        rows[(mo.group(1), mo.group(2))][int(mo.group(3))] = j["BLEU"]
print(f"{'method':8s} {'lr':7s} {'n':>2s}  BLEU mean±sd  (per-seed)")
for (meth, lr), seeds in sorted(rows.items()):
    vals = [seeds[s] for s in sorted(seeds)]
    n = len(vals)
    if n >= 2:
        print(f"{meth:8s} {lr:7s} {n:2d}  {st.mean(vals):.3f}±{st.stdev(vals):.3f}  {[round(v,3) for v in vals]}")
    else:
        print(f"{meth:8s} {lr:7s} {n:2d}  {vals[0]:.3f}  (n=1)")
print()
print("Reference (already available, lr=1e-2 fixed by the protocol): Fisher 26.744±0.023 / Vanilla-96K 25.781±0.215")
print("Reference: LoRA r1 36.287±0.256 / WaveFT 38.743±0.429")
print("Reading: if Fisher/Vanilla at 3e-3 or 3e-2 still trail LoRA by more than 5 BLEU,")
print("         the gap is a property of the methods rather than an artifact of the missing lr grid.")
PY
echo "=================================================="
echo "[$TAG] all finished, fail=$fail"
exit $fail
