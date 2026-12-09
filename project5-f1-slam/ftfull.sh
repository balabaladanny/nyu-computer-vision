# Train the backbone on every train-fold clip (ftw.py), cache the train features with it (featw.py), score with loc_head.py
exec < /dev/null
export BIN=10
feat() { for g in 0 1; do CUDA_VISIBLE_DEVICES=$g PART=$g SPLIT=train N=$1 timeout 4800 python featw.py > f$g.log 2>&1 & done; wait; tail -qn 1 f?.log; }
N_CLIPS=80 timeout 600 python ftw.py cache | tail -1                       # short trial of the whole path
FT_EPOCHS=1 timeout 900 python -u ftw.py train 2>&1 | tail -n 2
feat 100
EPOCHS=5 ROOT=. timeout 900 python loc_head.py > smoke.log 2>&1
grep -q "GRU.*val_seen" smoke.log || { tail -n 30 f?.log smoke.log; exit 1; }
grep "GRU\|keys" smoke.log f0.log; rm -f ft.pt ft.csv feat_* frames_* val_*.csv smoke.log f?.log
timeout 7200 python ftw.py cache | tail -1
timeout 7200 python -u ftw.py train 2>&1 | grep "000/\|DONE\|Error"
rm -f /kaggle/tmp/rgb1.u8; [ -f ft.pt ] || exit 1
feat 0
N_MODELS=2 ROOT=. timeout 2400 python loc_head.py 2>&1 | grep "GRU\|Error"
