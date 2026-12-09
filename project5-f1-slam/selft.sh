# Self-training on the test clips of the seen tracks (as self.sh, test side only, folds shared by the two GPUs).
# Keeps the raw frame outputs (position, speeds, clip seconds) of every test clip for drive.py -> frames_test.csv.gz
export BIN=10 N_MODELS=2 DIAG=mix ASPEED=$(find /kaggle/input -name aspeed.pkl | head -1)
echo "sound speeds: $ASPEED"; [ -n "$ASPEED" ] || exit 1
run() { timeout 2400 python loc_head.py 2>&1 | grep -v "Warn\|step" > $1; }
FINAL=1 run base.log
python -c "import pandas as pd; f = pd.read_csv('frames_valmix.csv'); f[f.conf >= .8].to_csv('ps.csv', index=False); print('pseudo clips:', f[f.conf >= .8].clip_id.nunique(), 'of', f.clip_id.nunique())"
EPOCHS=1 N_MODELS=1 TEST=1 PSEUDO=ps.csv SELF=1 HOLD=0 run smoke.log; head -c 300 frames_heldmix0.csv || { cat smoke.log; exit 1; }   # short trial of the whole path
folds() { mkdir g$1; cd g$1; ln -s ../data data; cp ../*.py ../ps.csv .; export CUDA_VISIBLE_DEVICES=$1; shift; for j in $*; do TEST=1 PSEUDO=ps.csv SELF=1 HOLD=$j run t$j.log; done; }
(folds 0 0 1 2) & (folds 1 3 4) & wait
python -c "
import pandas as pd, glob
pd.concat([pd.read_csv(f, index_col=0) for f in sorted(glob.glob('g?/pseudo_predmix?.csv'))]).to_csv('self_test.csv')
pd.concat([pd.read_csv(f) for f in sorted(glob.glob('g?/frames_heldmix?.csv'))]).round(4).to_csv('frames_test.csv.gz', index=False)
pd.read_csv('frames_valmix.csv').round(4).to_csv('frames_base.csv.gz', index=False)"
cp pred_valmix.csv base_test.csv; tail -n 3 base.log g?/*.log; wc -l self_test.csv base_test.csv; ls -la
