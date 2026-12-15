#!/usr/bin/env bash
# Reruns all experiments and analyses (CPU only; existing result files are skipped).
set -euo pipefail
python data/download.py
for d in ckd ilpd hcv pima thyroid; do
  python experiments/run_benchmark.py --dataset $d --methods RefNet RefNet-Additive FT-Transformer TabNet \
      LR SVM kNN MLP RF ET XGBoost LightGBM CatBoost EBM
  R=3; [ "$d" = "thyroid" ] && R=1      # Thyroid ablations: first CV repeat only (see paper)
  python experiments/run_benchmark.py --dataset $d --repeats $R --methods Abl-FixedBounds Abl-NoAnchor \
      Abl-DataRanges Abl-RawEncoding Abl-NoAdditive Abl-NoAttention
  python experiments/run_robustness.py --dataset $d --mode missing
  python experiments/run_robustness.py --dataset $d --mode lcurve
done
python experiments/run_transfer.py
python experiments/explain_refnet.py            # RefNet-A (main interpretability analysis)
python experiments/explain_refnet.py --full     # RefNet-I (additive share of the logit)
python experiments/analyze.py
python experiments/analyze_robustness.py
for v in "hcv noALP" "hcv obsALP" "pima noGlucose" "pima noOGTT" "ckd noDefining" "ckd complete" \
         "ckd completeNoDefining" "thyroid noContext" "thyroid completeNoContext" "thyroid noT3"; do
  set -- $v
  python experiments/run_sensitivity.py --dataset $1 --variant $2
done
for d in ckd ilpd hcv pima thyroid; do python experiments/boundary_stability.py $d 50; done
python experiments/export_splits.py
python experiments/analyze_revision.py

