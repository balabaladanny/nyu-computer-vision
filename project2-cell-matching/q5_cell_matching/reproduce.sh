#!/bin/bash
# Regenerates the submitted Kaggle file (submission.csv) from the competition data (data/) and the provided model
# outputs (cache/), then compares it byte-for-byte with expected_submission.csv.   Usage:  bash reproduce.sh
# Runtime ~25 min on a laptop CPU (the 10 registration methods run in parallel).
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=.
PY=${PYTHON:-python3}
mkdir -p analysis/methods analysis/logs

echo "[1/6] ten registration methods (cell-centroid maps, cell-probability maps, multi-section voting; 3 mask sources)"
reg() { $PY register_method.py "$@" > "analysis/logs/reg_$2.log" 2>&1; }
reg --name A --iv-cache cache/iv_v2_test --ex-cache cache/ex_v2_test_c-1 &
reg --name B --iv-cache cache/iv_v2_test --ex-cache cache/ex_v3_test_c-1_aug &
reg --name C --iv-cache cache/iv_v2_test --ex-cache cache/ex_v3_test_c-1 --ex-prob cache/ex_v3_prob_test &
reg --name D --iv-cache cache/iv_v2_test --ex-cache cache/ex_v3_test_c-1 --ex-prob cache/ex_v3_prob_test --vote &
reg --name E --iv-cache cache/iv_v2_test --ex-cache cache/cpsam_ex_test &
reg --name F --iv-cache cache/iv_v2_test --ex-cache cache/cpsam_ex_test --ex-prob cache/cpsam_ex_prob_test &
reg --name G --iv-cache cache/iv_v2_test --ex-cache cache/cpsam_ex_test --ex-prob cache/cpsam_ex_prob_test --vote &
reg --name H --iv-cache cache/cpsam_iv_test --ex-cache cache/cpsam_ex_test &
reg --name I --iv-cache cache/cpsam_iv_test --ex-cache cache/cpsam_ex_test --ex-prob cache/cpsam_ex_prob_test &
reg --name J --iv-cache cache/cpsam_iv_test --ex-cache cache/cpsam_ex_test --ex-prob cache/cpsam_ex_prob_test --vote &
wait

echo "[2/6] consensus over the ten methods, then affine refit through all agreeing methods' mutual matches"
$PY consensus.py --methods A,B,C,D,E,F,G,H,I,J --prefer I,F,C,H,E --out analysis/consensus_all10.pkl > analysis/logs/consensus.log
$PY refit_consensus.py --cons analysis/consensus_all10.pkl --iv-cache cache/cpsam_iv_test --ex-cache cache/cpsam_ex_test --out analysis/consensus_fam_refit.pkl

echo "[3/6] alignment refinement for weakly supported regions (field offsets, section-to-section links, neighbour templates)"
$PY analysis/make_test_fields.py
$PY analysis/test_exex_pairs.py > analysis/logs/exex.log
$PY analysis/test_neighbor.py > analysis/logs/neighbor.log
$PY analysis/select_align.py --margin 2

echo "[4/6] final transforms + regions allowed to output pairs (leaderboard-verified decisions, see the scripts)"
$PY analysis/make_final_transforms.py
# region 1b3772: transform propagated from the confident regions through section links (its consensus transform had an out-of-cluster rotation/scale)
$PY analysis/chain_from_confident.py --base analysis/consensus_final1.pkl --region 1b3772 --out analysis/consensus_final2.pkl > analysis/logs/chain.log
# plausibility rule: regions whose transform scale lies outside their mouse's confident range (+-0.03) output no pairs
$PY analysis/plausibility_filter.py --transforms analysis/consensus_final2.pkl --accept-in analysis/accept_final1.json --out analysis/accept_final_v4.json

echo "[5/6] masks for unpaired cells: run-1 cells confirmed by both run 2 and run 3"
$PY analysis/make_fill.py --tag v2of2

echo "[6/6] pairs (mutual nearest neighbours under the final transforms) and the submission file"
$PY run.py --split test --iv-cache cache/cpsam2_iv_test --ex-cache cache/cpsam2_ex_test --transform-pkl analysis/consensus_final2.pkl \
  --accept-json analysis/accept_final_v4.json --min-support 1 --min-pairs 1 --min-ex-rank 0 --pair-min-area-ex 60 --tol 6 --max-dist 6 \
  --fill-iv-cache cache/fill_v2of2_iv_test --fill-ex-cache cache/fill_v2of2_ex_test --out submission.csv | tail -1

if cmp -s submission.csv expected_submission.csv; then echo "OK: submission.csv is byte-identical to expected_submission.csv"; else echo "MISMATCH: submission.csv differs from expected_submission.csv"; exit 1; fi
