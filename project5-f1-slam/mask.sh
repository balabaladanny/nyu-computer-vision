# Preprocessing pilot 2 on 5 tracks: car-body mask, tighter crop, the TA's crop (top 160 rows, middle 54% of the
# width; same pixel scale as ours), lower resolution, lower frame rate. Every way is
# scored twice: the usual val_seen, and with the cars 0-2 of cars.py never trained on (their val clips = unseen cars).
exec < /dev/null                                   # ffmpeg under `timeout` stops for good if it can read the terminal
export TRACKS=2025_mexico_city,2025_spanish,2025_british,2025_azerbaijan,2025_canadian
timeout 2400 python cars.py || exit 1
python -c "import pandas as pd; c = pd.read_csv('car.csv'); c[c.car < 3].to_csv('drop.csv', index=False)"
run() {   # run <name> <env...>: cache features in ./<name>, then train + score the head there, twice
  d=$1; shift; mkdir -p $d; cd $d; ln -sf ../data data; cp ../*.py .
  env "$@" CUDA_VISIBLE_DEVICES=$G timeout 2400 python features.py > feat.log 2>&1
  for k in all nocar; do
    env "$@" ROOT=. BIN=10 CUDA_VISIBLE_DEVICES=$G DROP=$([ $k = nocar ] && echo ../drop.csv) timeout 900 python loc_head.py 2>&1 | grep "GRU" > $k.log
    python -c "import pandas as pd; r = pd.read_pickle('head_val_seen0.pkl'); h = r.index.isin(pd.read_csv('../drop.csv').clip_id); print('$d $k: cars 0-2', h.sum(), r[h][['score', 'track', 's_start', 's_span', 's_path']].mean().round(4).tolist(), '| other cars', (~h).sum(), r[~h][['score', 'track', 's_start', 's_span', 's_path']].mean().round(4).tolist())" >> ../result.txt
  done
  rm -f feat_train.npy; cd ..; echo "== $d $@: $(tail -1 $d/feat.log)"
}
(G=0; run base; run mask MASK=../mask.npy ROWS=360 H=252; run crop160 ROWS=160 H=112; run ta ROWS=160 COLS=346 H=112 W=238) &
(G=1; run low H=98 W=308; run lower H=70 W=224; run fps2 EVERY=10 FPS=2.5) &
wait
cat result.txt
