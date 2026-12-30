#!/usr/bin/env bash
# ============================================================================
# Full DoRA r=1 grid on the GPT-2-Medium 98K matrix
# 2 tasks (E2E + WebNLG) x 3 lrs {1e-4,2e-4,5e-4} (the same as the LoRA-98K grid) x 3 seeds
# = 18 runs, scheduled in three waves (8+8+2), about 4.5-5h per wave.
#
# DoRA has 122,880 parameters (LoRA 98,304 + decomposition vector m 24,576, +25.0% intrinsic overhead).
# Afterwards the GPT-2 98K matrix has 3 seeds for all of LoRA/DoRA/FourierFT (vanilla)/Fisher/WaveFT/LoCA,
# which completes the main line of the paper's three-level matrix (GPT-2 98K / Llama 426K / NLU).
#
# Card assignment (example; adjust to the cards that are free on your machine).
# Card assignment (example; adjust to the cards that are free on your machine).
# Do not use cards that are occupied by other running jobs.
# ============================================================================
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PYTHON_EXEC=${PYTHON_EXEC:-/usr/local/bin/python}
RESULTS_ROOT=${RESULTS_ROOT:-results}
LOG_DIR=$RESULTS_ROOT/_wave_logs
CFG=experiments/configs/_gaussian_es
TAG=gpt2_dora98k_0904
mkdir -p "$LOG_DIR"

echo "===== preflight ====="
"$PYTHON_EXEC" -c "import torch,torch_npu;print('[preflight] sys ok, npu',torch.npu.is_available())" || exit 2
echo "[preflight] using the listed free cards"
echo "===== preflight done ====="
echo

declare -a PIDS=() NAMES=() CARDS=()

launch() {  # launch <task> <lr> <seed> <card>
  local task="$1" lr="$2" seed="$3" card="$4"
  local cfgname name
  if [ "$task" = "e2e" ]; then cfgname="gpt2_medium_e2e_dora_r1_match98k_b64.yaml"; else cfgname="gpt2_medium_webnlg_dora_r1_match98k_b64_10e.yaml"; fi
  name="${task}_dora_lr${lr}_s${seed}"
  local log="$LOG_DIR/${TAG}_${name}_npu${card}.log"
  echo "[launch] $name -> NPU $card"
  ASCEND_RT_VISIBLE_DEVICES=$card ACCELERATE_MIXED_PRECISION=no \
    nohup "$PYTHON_EXEC" -u experiments/run.py \
      --config "$CFG/$cfgname" --seed "$seed" --lr "$lr" \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_${name}" \
      --npu_disable_amp --save_adapter > "$log" 2>&1 &
  PIDS+=("$!"); NAMES+=("$name"); CARDS+=("$card")
  sleep 15
}

wait_all() {
  local fail=0
  for i in "${!PIDS[@]}"; do
    wait "${PIDS[$i]}" && echo "[done] ${NAMES[$i]} (npu${CARDS[$i]}) OK" \
      || { echo "[done] ${NAMES[$i]} (npu${CARDS[$i]}) FAILED"; fail=1; }
  done
  return $fail
}

# ---------- Wave 1 (8 runs): E2E s42/s43 full grid + E2E s44 at 1e-4 + WebNLG s42 at 1e-4 ----------
launch e2e    1e-4 42 0
launch e2e    2e-4 42 1
launch e2e    5e-4 42 2
launch e2e    1e-4 43 9
launch e2e    2e-4 43 10
launch e2e    5e-4 43 11
launch e2e    1e-4 44 12
launch webnlg 1e-4 42 15
wait_all; w1=$?
echo "[wave1] finished (fail=$w1)"

# ---------- Wave 2 (8 runs): the remaining E2E s44 runs + the remaining WebNLG runs ----------
PIDS=(); NAMES=(); CARDS=()
launch e2e    2e-4 44 0
launch e2e    5e-4 44 1
launch webnlg 2e-4 42 2
launch webnlg 5e-4 42 9
launch webnlg 1e-4 43 10
launch webnlg 2e-4 43 11
launch webnlg 5e-4 43 12
launch webnlg 1e-4 44 15
wait_all; w2=$?
echo "[wave2] finished (fail=$w2)"

# ---------- Wave 3 (2 runs): the remaining WebNLG s44 runs ----------
PIDS=(); NAMES=(); CARDS=()
launch webnlg 2e-4 44 0
launch webnlg 5e-4 44 1
wait_all; w3=$?

# ---------- Summary ----------
echo
echo "========== GPT-2 DoRA-98K grid summary (BLEU; rows = task x lr, columns = seed) =========="
"$PYTHON_EXEC" - <<'PY'
import glob, json, os, re
from collections import defaultdict
import statistics as st
grid = defaultdict(dict)
for d in glob.glob("results/*gpt2_dora98k_0904*/"):
    m = os.path.join(d, "metrics.json")
    if not os.path.isfile(m): continue
    j = json.load(open(m))
    mo = re.search(r"(e2e|webnlg)_dora_lr([0-9e.\-]+)_s(\d+)$", os.path.basename(d.rstrip("/")))
    if not mo or j.get("BLEU") is None: continue
    grid[(mo.group(1), mo.group(2))][int(mo.group(3))] = j
for task in ("e2e", "webnlg"):
    print(f"--- {task} ---")
    for lr in ("1e-4", "2e-4", "5e-4"):
        g = grid.get((task, lr), {})
        row = [g.get(s, {}).get("BLEU") for s in (42, 43, 44)]
        cells = " ".join(f"{v:7.3f}" if v is not None else "      -" for v in row)
        if all(v is not None for v in row):
            mean, sd = st.mean(row), st.stdev(row)
            agg = lambda k: st.mean([j[k] for j in g.values()])
            print(f"lr={lr:>5} | {cells} | mean {mean:.3f}±{sd:.3f} | {agg('time_min'):.0f}min {agg('peak_mem_gb'):.2f}GB params={g[42].get('trainable_params')}")
        else:
            print(f"lr={lr:>5} | {cells} | incomplete n={len(g)}")
PY
echo "======================================================================"
fail=$(( w1 + w2 + w3 > 0 ? 1 : 0 ))
echo "[$TAG] all finished, fail=$fail"
exit $fail
