#!/bin/bash
# Repeated stratified speaker-level splits on the real sites (Androids + EATD): EATD's test split has only
# 5 depressed participants, so one split gives a very wide AUC interval. 10 splits x {inf, 8, 4}.
R=${ROUNDS:-200}; OUT=${OUT:-results_splitrep}; SITES=${SITES:-"androids eatd"}
mkdir -p $OUT
for k in 0 1 2 3 4 5 6 7 8 9; do
  for e in inf 8 4; do
    n=e${e}_split${k}
    [ -f $OUT/$n/results.json ] && continue
    python scripts/train_federated.py --data available --set split_seed=$k --seed $k --data-seed $k \
      --rounds $R --target-eps $e --set eval.n_boot=200 --set eval.mc_samples=0 --set eval.missing_modality=false \
      --set fl.eval_every=50 --set dp.clip=${CLIP:-0.0228} --set eval.site_audit_perm=200 --set results_dir=$OUT --run-name $n > $OUT/$n.log 2>&1 \
      && echo "done $n" || echo "FAILED $n"
  done
done
echo SPLITREP_DONE
