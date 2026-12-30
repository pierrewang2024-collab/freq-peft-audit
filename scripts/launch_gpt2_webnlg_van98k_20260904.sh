#!/usr/bin/env bash
# ============================================================================
# GPT-2 WebNLG vanilla FourierFT-98K 3seed（2026-09-04）
#
# Complete the last missing method of the WebNLG 98K matrix (previously only the non-strict 96K version existed).
# n_freq=1024×96 = 98,304 parameters, exactly matching LoRA r=1; the protocol is isomorphic to the E2E vanilla98k setting
# (fixed lr, 3 seeds s42/43/44). Afterwards the method set of the WebNLG 98K matrix is complete:
# LoRA / DoRA / vanilla-FourierFT / Fisher / WaveFT / LoCA。
#
# Card assignment: adjust to the cards that are free on your machine, and make sure
# no other job is still running on them.
# About 90-100 min expected.
#
# How to launch (with nohup, to survive disconnects):
#   nohup bash scripts/launch_gpt2_webnlg_van98k_20260904.sh > results/_wave_logs/webnlg_van98k_launcher.log 2>&1 & disown
# ============================================================================
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PYTHON_EXEC=${PYTHON_EXEC:-/usr/local/bin/python}
RESULTS_ROOT=${RESULTS_ROOT:-results}
LOG_DIR=$RESULTS_ROOT/_wave_logs
CFG=experiments/configs/_gaussian_es
TAG=webnlg_van98k_0904
mkdir -p "$LOG_DIR"

echo "===== preflight ====="
"$PYTHON_EXEC" -c "import torch,torch_npu;print('[preflight] sys ok, npu',torch.npu.is_available())" || exit 2
nd=$(grep -l "DONE in" $LOG_DIR/gpt2_dora98k_0904_webnlg_*.log 2>/dev/null | wc -l)
if [ "$nd" -lt 7 ]; then
  echo "[warn] another job may still be running on the assigned cards"
  echo "[warn] ignore this warning if the cards are confirmed to be free (continuing automatically in 10s)"
  sleep 10
fi
echo "===== preflight done ====="
echo

declare -a PIDS=() NAMES=() CARDS=()
launch() {  # launch <seed> <card>
  local seed="$1" card="$2"
  local name="van98k_s${seed}"
  local log="$LOG_DIR/${TAG}_${name}_npu${card}.log"
  echo "[launch] $name -> NPU $card"
  ASCEND_RT_VISIBLE_DEVICES=$card ACCELERATE_MIXED_PRECISION=no \
    nohup "$PYTHON_EXEC" -u experiments/run.py \
      --config "$CFG/gpt2_medium_webnlg_vanilla_98k_b64.yaml" --seed "$seed" \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_${name}" \
      --npu_disable_amp --save_adapter > "$log" 2>&1 &
  PIDS+=("$!"); NAMES+=("$name"); CARDS+=("$card")
  sleep 15
}

launch 42 2
launch 43 9
launch 44 10

fail=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}" && echo "[done] ${NAMES[$i]} (npu${CARDS[$i]}) OK" \
    || { echo "[done] ${NAMES[$i]} (npu${CARDS[$i]}) FAILED"; fail=1; }
done

echo
echo "========== WebNLG vanilla-98K 3-seed summary =========="
"$PYTHON_EXEC" - <<'PY'
import glob, json, os, re
import statistics as st
rows = {}
for d in glob.glob("results/*webnlg_van98k_0904*/"):
    m = os.path.join(d, "metrics.json")
    if not os.path.isfile(m): continue
    j = json.load(open(m))
    mo = re.search(r"van98k_s(\d+)$", os.path.basename(d.rstrip("/")))
    if mo and j.get("BLEU") is not None:
        rows[int(mo.group(1))] = j
if len(rows) == 3:
    bleus = [rows[s]["BLEU"] for s in (42, 43, 44)]
    agg = lambda k: st.mean([rows[s][k] for s in (42, 43, 44)])
    print(f"vanilla-98K WebNLG: BLEU={st.mean(bleus):.3f}±{st.stdev(bleus):.3f} "
          f"(per seed: {[round(b,3) for b in bleus]})")
    print(f"  CIDEr={agg('CIDEr'):.3f} METEOR={agg('METEOR'):.2f} TER={agg('TER'):.2f} "
          f"{agg('time_min'):.0f}min {agg('peak_mem_gb'):.2f}GB params={rows[42].get('trainable_params')}")
    print("Comparison: LoRA / DoRA / fisher / waveft / loca (WebNLG 98K matrix)")
else:
    print(f"incomplete n={len(rows)}: " + str({s: round(j.get('BLEU', -1), 3) for s, j in rows.items()}))
PY
echo "=================================================="
echo "[$TAG] all finished, fail=$fail"
exit $fail
