#!/usr/bin/env bash
# ============================================================================
# Completing 3 seeds for Llama-3-8B Fisher / Vanilla
#
# Precondition: all runs of the first-wave Fisher/Vanilla LR grid are finished; this script scans the
# finished grid runs automatically and takes the lr with the highest BLEU as the selected value (no manual judgment needed). If the grid is not finished,
# the script refuses to start.
#
# 4 runs (each about 92h of training + eval, 2070 steps x 155-160 s/it):
# Fisher  s43/44 at the selected lr  -> cards 0/1
# Vanilla s43/44 at the selected lr  -> cards 2/9
# Expected duration: about four days including evaluation, which completes 3 seeds for the whole Llama matrix.
#
# Card assignment (adjust to the cards that are free on your machine).
#
# How to launch (with nohup, to survive disconnects):
#   nohup bash scripts/launch_llama3_wave3_fisher_vanilla_20260905.sh > results/_wave_logs/llama3_wave3_launcher.log 2>&1 & disown
# ============================================================================
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PYTHON_EXEC=${PYTHON_EXEC:-/usr/local/bin/python}
RESULTS_ROOT=${RESULTS_ROOT:-results}
LOG_DIR=$RESULTS_ROOT/_wave_logs
CFG=experiments/configs/_llama3_8b
TAG=llama3_wave3_0905
mkdir -p "$LOG_DIR"

echo "===== preflight ====="
"$PYTHON_EXEC" -c "import torch,torch_npu;print('[preflight] sys ok, npu',torch.npu.is_available())" || exit 2

# The lr is selected automatically: the metrics of the grid training runs were not written because of the eval OOM, so the selection
# uses the eval-only re-scores instead (see eval_llama3_fishvan_20260905.sh).
declare -A BEST_LR
for method in fisher vanilla; do
  BEST_LR[$method]=$("$PYTHON_EXEC" - <<PY
import glob, json, os, re, sys
best_lr, best_bleu = None, -1.0
for d in glob.glob("results/*llama3_fisheval_0905_${method}_*/"):
    m = os.path.join(d, "metrics.json")
    if not os.path.isfile(m):
        continue
    j = json.load(open(m))
    if j.get("BLEU") is None:
        continue
    tag = os.path.basename(d.rstrip("/"))
    mo = re.search(r"${method}_lr([0-9e.\-]+)_s42\$", tag)
    if not mo:
        continue
    lr, bleu = mo.group(1), j["BLEU"]
    print(f"  [grid] ${method} lr={lr}  BLEU={bleu:.3f}", file=sys.stderr)
    if bleu > best_bleu:
        best_bleu, best_lr = bleu, lr
if best_lr is None:
    print("[error] no re-scored result for ${method} -- run eval_llama3_fishvan_20260905.sh first", file=sys.stderr)
    sys.exit(1)
print(f"[selected] ${method} best lr={best_lr} (BLEU={best_bleu:.3f})", file=sys.stderr)
print(best_lr)
PY
  ) || exit 2
  BEST_LR[$method]=$(echo "${BEST_LR[$method]}" | tail -1)
done
echo "===== preflight done (fisher lr=${BEST_LR[fisher]}, vanilla lr=${BEST_LR[vanilla]}) ====="
echo

declare -a PIDS=() NAMES=() CARDS=()
launch() {
  local method="$1" seed="$2" lr="$3" card="$4"
  local cfgname name
  if [ "$method" = "fisher" ]; then
    cfgname="llama3_8b_webnlg_fisher_topk_426k_b64.yaml"
  else
    cfgname="llama3_8b_webnlg_vanilla_426k_b64.yaml"
  fi
  name="${method}_lr${lr}_s${seed}"
  local log="$LOG_DIR/${TAG}_${name}_npu${card}.log"
  echo "[launch] $name -> NPU $card"
  ASCEND_RT_VISIBLE_DEVICES=$card ACCELERATE_MIXED_PRECISION=no \
    nohup "$PYTHON_EXEC" -u experiments/run.py \
      --config "$CFG/$cfgname" --seed "$seed" --lr "$lr" \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_${name}" \
      --npu_disable_amp --save_adapter > "$log" 2>&1 &
  PIDS+=("$!"); NAMES+=("$name"); CARDS+=("$card")
  sleep 20
}

# ---- NPU0/1: Fisher s43/44；NPU2/9: Vanilla s43/44 ----
launch fisher  43 "${BEST_LR[fisher]}"  0
launch fisher  44 "${BEST_LR[fisher]}"  1
launch vanilla 43 "${BEST_LR[vanilla]}" 2
launch vanilla 44 "${BEST_LR[vanilla]}" 9

echo
echo "[$TAG] launched ${#PIDS[@]} jobs (~92h each)"
echo "[$TAG] tracking: tail -f $LOG_DIR/${TAG}_*.log"
echo "[$TAG] progress: grep -l 'DONE in' $LOG_DIR/${TAG}_*.log | wc -l   # expected 4"
echo "[$TAG] real errors: grep -l 'Traceback' $LOG_DIR/${TAG}_*.log | xargs grep -L 'Connection refused'"
fail=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}" && echo "[done] ${NAMES[$i]} (npu${CARDS[$i]}) OK" \
    || { echo "[done] ${NAMES[$i]} (npu${CARDS[$i]}) FAILED"; fail=1; }
done

echo
echo "========== Fisher/Vanilla Llama 3-seed summary (wave 1: s42 grid + this wave: s43/44) =========="
"$PYTHON_EXEC" - <<'PY'
import glob, json, os, re
from collections import defaultdict
import statistics as st
groups = defaultdict(dict)
for d in glob.glob("results/*llama3_lrgrid_0901_fisher_*/") + glob.glob("results/*llama3_lrgrid_0901_vanilla_*/") + glob.glob("results/*llama3_wave3_0905_*/"):
    m = os.path.join(d, "metrics.json")
    if not os.path.isfile(m):
        continue
    j = json.load(open(m))
    tag = os.path.basename(d.rstrip("/"))
    mo = re.search(r"(fisher|vanilla)_lr([0-9e.\-]+)_s(\d+)$", tag)
    if not mo or j.get("BLEU") is None:
        continue
    groups[(mo.group(1), mo.group(2))][int(mo.group(3))] = j
for (method, lr), seeds in sorted(groups.items()):
    vals = [j["BLEU"] for j in seeds.values()]
    if len(seeds) < 3:
        print(f"{method:8} @{lr} seeds={sorted(seeds)} ** incomplete n={len(seeds)} **")
        continue
    agg = lambda k: st.mean([j[k] for j in seeds.values()])
    print(f"{method:8} @{lr} n=3  BLEU={st.mean(vals):.3f}±{st.stdev(vals):.3f}  "
          f"CIDEr={agg('CIDEr'):.3f}  METEOR={agg('METEOR'):.2f}  "
          f"TER={agg('TER'):.2f}  train={agg('train_phase_min'):.0f}min  mem={agg('peak_mem_gb'):.2f}GB")
    print(f"{'':8} per-seed BLEU: {[round(j['BLEU'],3) for _,j in sorted(seeds.items())]}")
print()
print("Reference for the Llama 426K matrix: LoRA 29.884±0.118 | DoRA 29.932±0.347 | LoCA 29.018±0.519 | WaveFT (completed later)")
PY
echo "======================================================================"
echo "[$TAG] all finished, fail=$fail"
exit $fail
