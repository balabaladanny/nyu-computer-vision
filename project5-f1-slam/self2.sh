# Two rounds of self-training on the seen tracks. Round 1 = selft.sh (pseudo labels: the head's confident answers,
# conf >= .8). Round 2: the pseudo labels are the round-1 frame positions after redecode.py. 5 folds each round: a clip
# never learns its own guess. GPU 1: val_seen, scored after every step (val.txt). GPU 0: the test clips ->
# rd_base.csv (no self-training), rd1_test.csv (= r1's seen rows), rd2_test.csv, f1/f2_test.csv.gz (frame outputs).
export BIN=10 N_MODELS=2 DIAG=mix ASPEED=$(find /kaggle/input -name aspeed.pkl | head -1)
echo "sound speeds: $ASPEED"; [ -n "$ASPEED" ] || exit 1
go() { mkdir -p $1; cd $1; ln -sf ../data data; cp ../*.py .; }
keep() { python -c "import pandas as pd; f = pd.read_csv('$1'); f[f.conf >= .8].to_csv('ps.csv', index=False); print('pseudo clips:', f[f.conf >= .8].clip_id.nunique(), 'of', f.clip_id.nunique())"; }
rounds() {   # rounds "<loc_head flags>" "<redecode flags>": ps.csv -> round 1 -> redecode -> round 2 -> redecode
  for r in 1 2; do
    for j in 0 1 2 3 4; do env $1 PSEUDO=ps.csv SELF=1 HOLD=$j timeout 2400 python loc_head.py 2>&1 | grep -v "Warn\|step" > r$r$j.log; done
    python -c "import pandas as pd, glob; pd.concat([pd.read_csv(f) for f in sorted(glob.glob('frames_heldmix?.csv'))]).round(4).to_csv('../f${r}_$3.csv.gz', index=False)"
    echo "round $r: $(tail -n 1 r${r}0.log)"; env $2 python redecode.py ../f${r}_$3.csv.gz ../rd${r}_$3.csv ps.csv | tail -n 1
  done; }
(export CUDA_VISIBLE_DEVICES=0; go t; FINAL=1 timeout 2400 python loc_head.py 2>&1 | grep -v "Warn\|step" > base.log; keep frames_valmix.csv
  EPOCHS=1 N_MODELS=1 TEST=1 PSEUDO=ps.csv SELF=1 HOLD=0 timeout 600 python loc_head.py > smoke.log 2>&1      # short trial of the whole path
  FINAL=1 python redecode.py frames_heldmix0.csv smoke.csv smoke_f.csv && head -c 200 smoke_f.csv || { tail -n 30 smoke.log; exit 1; }
  FINAL=1 python redecode.py frames_valmix.csv ../rd_base.csv | tail -n 1
  rounds TEST=1 FINAL=1 test; cp pred_valmix.csv ../base_test.csv) > t.txt 2>&1 &
(export CUDA_VISIBLE_DEVICES=1; go v; timeout 2400 python loc_head.py 2>&1 | grep -v "Warn\|step" > base.log; keep frames_val_seenmix0.csv
  echo "confident clips, no self-training:"; python redecode.py ps.csv ../rd0_val.csv | tail -n 1
  rounds "" "" val) > val.txt 2>&1 &
wait
cat t.txt val.txt; tail -n 2 t/base.log v/base.log; wc -l rd*.csv; ls -la
