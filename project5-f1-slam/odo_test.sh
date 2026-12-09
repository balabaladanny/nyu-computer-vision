# Odometry steps of the new-track test clips from the two models of odo_full.sh (p5-prep output):
# odo_pred_test.pkl (model scored on the held-out tracks) and odo_pred_test_all.pkl (model trained on those too).
exec < /dev/null                                   # ffmpeg under `timeout` stops for good if it can read the terminal
export H=144 W=256
P=$(dirname $(find /kaggle/input -path '*p5-prep*' -name odo.csv | head -1)); ls -la $P $P/val $P/all; [ -f $P/all/odo.pt ] || exit 1
CUDA_VISIBLE_DEVICES=0 timeout 4000 python -u odo_test.py $P/val/odo.pt odo_pred_test.pkl 2>&1 | grep -v Warn &
CUDA_VISIBLE_DEVICES=1 timeout 4000 python -u odo_test.py $P/all/odo.pt odo_pred_test_all.pkl 2>&1 | grep -v Warn &
wait
cp $P/val/odo_pred_val_unseen.pkl .
