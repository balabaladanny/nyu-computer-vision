# Self-training on seen tracks: the head's confident answers (conf >= .8) on clips it never trained on become extra
# training clips (5 folds, a clip never learns its own guess). GPU 1: tried on val_seen, where it can be scored.
# GPU 0: the same on the test clips -> self_test.csv.
export BIN=10 N_MODELS=2 DIAG=mix ASPEED=$(find /kaggle/input -name aspeed.pkl | head -1)
echo "sound speeds: $ASPEED"; [ -n "$ASPEED" ] || exit 1
go() { mkdir -p $1; cd $1; ln -sf ../data data; cp ../*.py .; }
keep() { python -c "import pandas as pd; f = pd.read_csv('$1'); f[f.conf >= .8].to_csv('ps.csv', index=False); print('pseudo clips:', f[f.conf >= .8].clip_id.nunique(), 'of', f.clip_id.nunique())"; }
run() { timeout 2400 python loc_head.py 2>&1 | grep -v "Warn\|step" > $1; }
(export CUDA_VISIBLE_DEVICES=1; go v; run base.log; keep frames_val_seenmix0.csv
  for j in 0 1 2 3 4; do PSEUDO=ps.csv SELF=1 HOLD=$j run v$j.log; done
  python -c "
import pandas as pd, glob
a, b = pd.read_pickle('head_val_seenmix0.pkl'), pd.concat([pd.read_pickle(f) for f in glob.glob('head_heldmix?.pkl')])
c = ['score', 'track', 's_start', 's_span', 's_path']
print('val_seen all', len(a), a[c].mean().round(4).tolist())
print('confident clips, before', len(b), a.loc[b.index, c].mean().round(4).tolist())
print('confident clips, after self-training', b[c].mean().round(4).tolist())
print('per track gain', (b.groupby('true_track').score.mean() - a.loc[b.index].groupby('true_track').score.mean()).round(3).to_dict())" > ../val.txt 2>&1) &
(export CUDA_VISIBLE_DEVICES=0; go t; FINAL=1 run base.log; keep frames_valmix.csv
  EPOCHS=1 N_MODELS=1 TEST=1 PSEUDO=ps.csv SELF=1 HOLD=0 run smoke.log; ls -la pseudo_predmix0.csv || { cat smoke.log; exit 1; }   # short trial of the whole path
  for j in 0 1 2 3 4; do TEST=1 PSEUDO=ps.csv SELF=1 HOLD=$j run t$j.log; done
  python -c "import pandas as pd, glob; pd.concat([pd.read_csv(f, index_col=0) for f in sorted(glob.glob('pseudo_predmix?.csv'))]).to_csv('../self_test.csv')"
  cp pred_valmix.csv ../base_test.csv) &
wait
cat val.txt; tail -n 3 v/*.log t/*.log; wc -l self_test.csv base_test.csv
