#!/usr/bin/env bash
# Member 2, steps 8-9: pick the world model (D-056), then run RQ1 with Member 3's loop.
# Takes a while (roughly 30-60 min). It commits and pushes nothing.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
TABLE=experiments/rq1/results/oracle_utility.npz
MANIFEST=experiments/rq1/results/MANIFEST.sha256
if [ -f "$MANIFEST" ] && [ -f "$TABLE" ] && ! sha256sum -c "$MANIFEST" >/dev/null 2>&1; then
  echo "The published table does not match $MANIFEST. Move it aside first." >&2
  exit 1
fi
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
  echo; echo "### per data seed (D-059)"
  python -m worldmodel.rq1_report experiments/rq1/worldmodel_chosen.yaml \
    --metrics experiments/rq1/results/stub_rq1_loop_metrics.csv
} 2>&1 | tee "$LOG"
echo; echo "Send me this file: $LOG"
sha256sum "$TABLE" > "$MANIFEST"
echo "refreshed $MANIFEST"
