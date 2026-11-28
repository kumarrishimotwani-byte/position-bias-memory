#!/usr/bin/env bash
# Member 2, steps 8-9: pick the world model (D-056), then run RQ1 with Member 3's loop.
# Takes a while (roughly 30-60 min). It commits and pushes nothing.
set -eu
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
LOG="$HOME/Downloads/m2_step9_output.txt"
mkdir -p "$HOME/Downloads"
{
  echo "## $(date -Is)  $(python -V)  threads=$OMP_NUM_THREADS"
  echo; echo "### tests"
  python -m pytest -q worldmodel
  echo; echo "### model choice (D-056)"
  python -m worldmodel.model_choice experiments/rq1/worldmodel.yaml
  echo; echo "### oracle sanity with the chosen model"
  python -m worldmodel.oracle experiments/rq1/worldmodel_chosen.yaml
  echo; echo "### utility report"
  python -m worldmodel.utility_report experiments/rq1/worldmodel_chosen.yaml
  echo; echo "### FAR-lite"
  python -m worldmodel.far_lite experiments/rq1/worldmodel_chosen.yaml
  echo; echo "### RQ1 with Member 3's loop"
  python -m worldmodel.rq1_loop experiments/rq1/worldmodel_chosen.yaml
} 2>&1 | tee "$LOG"
echo; echo "Send me this file: $LOG"
