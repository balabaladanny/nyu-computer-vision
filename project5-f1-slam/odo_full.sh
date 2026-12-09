# The odometry for the new tracks: 256x144 frames, loss on the summed heading (pilot: 0.664 -> 0.739, drift 10.3 -> 7.4 deg).
# GPU 0 trains on the train fold and is scored on the held-out tracks; GPU 1 also trains on the held-out tracks' clips
# (20 tracks instead of 17, for the test clips; the score it prints means nothing).
exec < /dev/null                                   # ffmpeg under `timeout` stops for good if it can read the terminal
export H=144 W=256 CUM=${CUM:-0.1}
df -h /kaggle/tmp | tail -1
N_TRAIN=${N_TRAIN:-5000} N_SEEN=0 N_UNSEEN=1130 timeout 15000 python -u odo_cache.py 2>&1 | grep "000/\|DONE"; df -h /kaggle/tmp | tail -1; ls -la odo.csv || exit 1
run() { mkdir $2; cd $2; ln -s ../data ../odo.csv ../*.py .
  CUDA_VISIBLE_DEVICES=$1 timeout 30000 python -u odo_train.py 2>&1 | grep --line-buffered "odometry\|distance error\|000/\|Error\|stop-loss" | sed -u "s/^/[$2] /" | tee ../$2.log; }
(run 0 val) &
(export FINAL=1; run 1 all) &
wait -n; grep -q stop-loss val.log && pkill -f odo_train.py; wait
