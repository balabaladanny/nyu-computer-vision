# Turning pilot: does the steering wheel help? Same clips as the 160x90 pilot (2,500 train / 600 held-out: 0.6457, drift 10.3 deg).
# One 256x144 full-frame cache; GPU 0 trains on the whole frame, GPU 1 on its lower half only (car and wheel, no scenery).
exec < /dev/null                                   # ffmpeg under `timeout` stops for good if it can read the terminal
export H=144 W=256
N_TRAIN=2500 N_SEEN=0 N_UNSEEN=600 timeout 9000 python -u odo_cache.py 2>&1; df -h /kaggle/tmp | tail -1; ls -la odo.csv || exit 1
mkdir low; cd low; ln -s ../data ../odo.csv ../*.py .; cd ..
(CUDA_VISIBLE_DEVICES=0 timeout 3600 python odo_train.py 2>&1 | grep -v "Warn\|^step" > full.log) &
(cd low; CUDA_VISIBLE_DEVICES=1 ROW0=72 timeout 3600 python odo_train.py 2>&1 | grep -v "Warn\|^step" > ../low.log) &
wait
echo == full frame; cat full.log; echo == lower half; cat low.log
