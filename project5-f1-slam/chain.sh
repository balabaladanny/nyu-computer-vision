# New tracks with joined drives, from the odometry of odo_full.sh / odo_test.sh (p5-submit output): map matching on the
# held-out tracks (scored) and on the test clips with both odometry models, then the pseudo-label head (5 folds,
# decoded with the sound speed unscaled). GPU 1: held-out tracks (scored); GPU 0: the test clips -> new_test.csv, new_testall.csv
f() { find /kaggle/input -path '*p5-submit*' -name $1 | head -1; }
export BIN=10 ASPEED=$(find /kaggle/input -name aspeed.pkl | head -1) DIAG=aud_a1
echo "sound speeds: $ASPEED, odometry: $(f odo_pred_test_all.pkl)"; [ -n "$ASPEED" ] && [ -n "$(f odo_pred_test_all.pkl)" ] || exit 1
timeout 900 python chain.py $(f odo_pred_val_unseen.pkl) $ASPEED links_train.csv val.csv 2025_hungarian 2025_australian 2025_austrian
timeout 900 python chain.py $(f odo_pred_test.pkl) $ASPEED links_validation.csv test.csv 2025_dutch 2025_miami 2025_são_paulo
timeout 900 python chain.py $(f odo_pred_test_all.pkl) $ASPEED links_validation.csv testall.csv 2025_dutch 2025_miami 2025_são_paulo
ls -la pseudo_val.csv pseudo_test.csv pseudo_testall.csv || exit 1
folds() { mkdir -p $1; cd $1; ln -sf ../data data; cp ../*.py .          # 5 folds of the pseudo-label head on pseudo_$1.csv
  for j in 0 1 2 3 4; do env $2 PSEUDO=../pseudo_$1.csv HOLD=$j timeout 700 python loc_head.py 2>&1 | grep -v "Warn\|step" > p$j.log; done; cd ..; }
(export CUDA_VISIBLE_DEVICES=1; folds val
  python -c "import pandas as pd, glob; r = pd.concat([pd.read_pickle(f) for f in glob.glob('val/head_heldaud_a1?.pkl')]); print('pseudo head:', len(r), r[['score', 'track', 's_start', 's_span', 's_path']].mean().round(4).to_dict())" > val.txt 2>&1) &
(export CUDA_VISIBLE_DEVICES=0; for d in test testall; do folds $d TEST=1
  python -c "import pandas as pd, glob; pd.concat([pd.read_csv(f, index_col=0) for f in sorted(glob.glob('$d/pseudo_predaud_a1?.csv'))]).to_csv('new_$d.csv')"; done) &
wait
cat val.txt; tail -n 2 val/p0.log test/p0.log; wc -l new_*.csv
