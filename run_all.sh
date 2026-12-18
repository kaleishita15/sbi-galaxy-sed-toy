#!/usr/bin/env bash
# Regenerate the summary JSONs and figures in this repo.
#
# Full run:
#   ./run_all.sh
#
# Quick verification run (smaller training sets; writes *_quick outputs):
#   ./run_all.sh --quick

set -euo pipefail
cd "$(dirname "$0")"

QUICK=0
if [[ "${1:-}" == "--quick" ]]; then
  QUICK=1
fi

export SBI_SED_QUICK="$QUICK"

if [[ -x ".venv/bin/python" ]]; then
  PYTHON=".venv/bin/python"
else
  PYTHON="python3"
fi

mkdir -p results figures

if [[ "$QUICK" == "1" ]]; then
  echo "Running QUICK mode. Outputs get a _quick suffix."
else
  echo "Running FULL mode. This can take 1--2 hours on CPU; no GPU is required."
fi

"$PYTHON" scripts/phase1_check.py
"$PYTHON" scripts/phase1_plot.py
"$PYTHON" scripts/phase2_train_eval.py
"$PYTHON" scripts/phase3_calibration_info.py
"$PYTHON" scripts/phase4_reference_audit.py
"$PYTHON" scripts/phase4_density_and_misspec.py

echo "Done. See results/ and figures/."
