#!/bin/bash
# build_paper_assets.sh - generate the paper figures and tables in one go
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-python3}"
LOG="$ROOT/results/_v3_full/aggregated/build_paper_$(date +%Y%m%d-%H%M%S).log"
mkdir -p "$ROOT/results/_v3_full/aggregated" "$ROOT/paper/figs" "$ROOT/paper/tables"
echo "[paper-build] $(date -Iseconds)" | tee -a "$LOG"

run() {
    local name="$1"; shift
    echo "=== [$name] $* ===" | tee -a "$LOG"
    "$@" 2>&1 | tee -a "$LOG" && echo "[$name] OK" | tee -a "$LOG" || echo "[$name] FAIL" | tee -a "$LOG"
}

run "aggregate" "$PYTHON_BIN" scripts/aggregate_main_results.py
[ -f scripts/diagnose_searcher_collapse.py ] && run "diagnose" "$PYTHON_BIN" scripts/diagnose_searcher_collapse.py
[ -f scripts/analyze_fitness_landscape.py ] && run "landscape" "$PYTHON_BIN" scripts/analyze_fitness_landscape.py
for f in fig2_freq_distribution fig6_deltaW_spectrum fig8_fitness_landscape fig3_pareto fig4_search_convergence fig5_training_curves fig7_token_attribution fig1_fallback_matplotlib; do
    [ -f "scripts/figs/${f}.py" ] && run "$f" "$PYTHON_BIN" "scripts/figs/${f}.py"
done
[ -f scripts/aggregate_flops_table.py ] && run "flops" "$PYTHON_BIN" scripts/aggregate_flops_table.py
[ -f scripts/build_main_results_table.py ] && run "main_tab" "$PYTHON_BIN" scripts/build_main_results_table.py

echo "[paper-build] DONE $(date -Iseconds)" | tee -a "$LOG"
ls "$ROOT/paper/figs/"*.pdf 2>/dev/null | sed 's/^/  - /' | tee -a "$LOG" || true
ls "$ROOT/paper/tables/"*.tex 2>/dev/null | sed 's/^/  - /' | tee -a "$LOG" || true
