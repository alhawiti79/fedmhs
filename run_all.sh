#!/usr/bin/env bash
# Run every FedMHS experiment in the order of the paper, then build the tables.
#
#   bash run_all.sh                 # real data (after scripts/extract_features.py)
#   DATA=synthetic ROUNDS=50 SEEDS="0 1" N_SHADOW=4 bash run_all.sh   # quick dry run
#
# Safe to re-run: a run whose results.json exists is skipped, so an interrupted
# sweep resumes where it stopped. Logs go to results/logs/.
set -euo pipefail
cd "$(dirname "$0")"

DATA=${DATA:-real}
CONFIG=${CONFIG:-configs/default.yaml}
SEEDS=${SEEDS:-"0 1 2 3 4"}
EPS_LIST=${EPS_LIST:-"inf 8 4 2 1"}
ABL_EPS=${ABL_EPS:-4}            # epsilon used for ablations and transfer
LIRA_EPS=${LIRA_EPS:-"inf 4"}
N_SHADOW=${N_SHADOW:-16}
ROUNDS=${ROUNDS:-}               # empty = value in the config
RESULTS=${RESULTS:-results}
SITES=${SITES:-"mmda mmpsy daic androids"}
mkdir -p "$RESULTS/logs"

ROUND_ARGS=()
[[ -n "$ROUNDS" ]] && ROUND_ARGS=(--rounds "$ROUNDS")

run() {  # run <name> <args...>
  local name=$1; shift
  if [[ -f "$RESULTS/$name/results.json" ]]; then
    echo "skip  $name (done)"; return
  fi
  echo "start $name  $(date '+%F %T')"
  python scripts/train_federated.py --config "$CONFIG" --data "$DATA" --run-name "$name" \
    --set "results_dir=$RESULTS" "${ROUND_ARGS[@]}" "$@" > "$RESULTS/logs/${name//\//_}.log" 2>&1 \
    || { echo "FAILED $name — see $RESULTS/logs/${name//\//_}.log"; exit 1; }
  echo "done  $name  $(date '+%F %T')"
}

echo "== 0. tests"
python tests/test_core.py | tail -1
python tests/test_data.py | tail -1

echo "== 1. clipping norm: non-private run, read the median per-participant gradient norm"
run tune/eps_inf_seed0 --target-eps inf --seed 0
CLIP=$(python - "$RESULTS/tune/eps_inf_seed0/results.json" <<'EOF'
import json, sys, statistics
log = json.load(open(sys.argv[1]))["training_log"]
norms = [v["median_grad_norm"] for row in log for k, v in row.items()
         if isinstance(v, dict) and "median_grad_norm" in v]
print(round(statistics.median(norms), 4))
EOF
)
echo "   clip = $CLIP"
SET_CLIP=(--set "dp.clip=$CLIP")

echo "== 2. main sweep: epsilon x seeds (Table 6.1, conformal 6.3, subgroups, missing modality)"
for eps in $EPS_LIST; do
  for s in $SEEDS; do
    run "main/eps${eps}_seed${s}" --target-eps "$eps" --seed "$s" "${SET_CLIP[@]}"
  done
done

echo "== 3. ablations at eps=$ABL_EPS (Table 6.5)"
declare -A ABL=(
  [fedavg_aggregation]="--set fl.aggregation=fedavg"
  [no_alignment]="--set loss.align=0"
  [no_item_heads]="--set model.use_items=false"
  [no_modality_dropout]="--set model.modality_dropout=0"
  [no_ditto]="--set fl.ditto_steps=0"
  [shared_sigma_only]="--set dp.per_site_personal_sigma=false"
  [no_personal_bounding]="--set fl.personal_decay=0 --set fl.head_max_norm=0"
  [silence_centred]="--set silence_center=true"
  [wide_model_d256]="--set model.d=256"
)
for name in "${!ABL[@]}"; do
  for s in $SEEDS; do
    # shellcheck disable=SC2086
    run "ablation/${name}_seed${s}" --target-eps "$ABL_EPS" --seed "$s" "${SET_CLIP[@]}" ${ABL[$name]}
  done
done

echo "== 3b. baselines (Table 5.2): local-only per site and centralised pooled training"
for eps in inf $ABL_EPS; do
  for s in $SEEDS; do
    run "baseline/pooled_eps${eps}_seed${s}" --target-eps "$eps" --seed "$s" --pool-sites "${SET_CLIP[@]}"
    for site in $SITES; do
      run "baseline/local_${site}_eps${eps}_seed${s}" --target-eps "$eps" --seed "$s" --only-site "$site" "${SET_CLIP[@]}"
    done
  done
done

echo "== 4. leave-one-site-out transfer at eps=$ABL_EPS (Section 6.4)"
for site in $SITES; do
  for s in $SEEDS; do
    run "transfer/holdout_${site}_seed${s}" --target-eps "$ABL_EPS" --seed "$s" --holdout-site "$site" "${SET_CLIP[@]}"
  done
done

echo "== 5. LiRA membership inference (Section 5.4)"
for eps in $LIRA_EPS; do
  if [[ -f "$RESULTS/lira/lira_report_eps${eps}.json" ]]; then echo "skip  lira eps=$eps"; continue; fi
  echo "start lira eps=$eps ($N_SHADOW shadows)  $(date '+%F %T')"
  python scripts/run_lira.py --config "$CONFIG" --data "$DATA" --target-eps "$eps" \
    --n-shadow "$N_SHADOW" --results-dir "$RESULTS" --set "dp.clip=$CLIP" "${ROUND_ARGS[@]}" \
    > "$RESULTS/logs/lira_eps${eps}.log" 2>&1 || { echo "FAILED lira eps=$eps"; exit 1; }
done

echo "== 6. tables"
python scripts/summarize.py --results "$RESULTS" --out "$RESULTS/tables.md"
echo "all done: $RESULTS/tables.md"
