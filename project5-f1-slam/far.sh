# Turning from far-pixel optical flow (TA codelab) against the odometry net, then each one through the joined-drive
# map matching on the held-out tracks (net alone = .7401 every clip alone / .7667 joined).
exec < /dev/null                                   # ffmpeg under `timeout` stops for good if it can read the terminal
f() { find /kaggle/input -name $1 | head -1; }
ODO=$(f odo_pred_val_unseen.pkl); ASPEED=$(f aspeed.pkl); echo "odometry: $ODO   sound speeds: $ASPEED"
[ -n "$ODO" ] && [ -n "$ASPEED" ] || exit 1
SMOKE=1 timeout 600 python -u far_yaw.py $ODO 2>&1 | grep -v Warn; ls odo_net+far.pkl && rm odo_net+far.pkl || exit 1
timeout 4800 python -u far_yaw.py $ODO 2>&1 | grep -v Warn; ls odo_net+far.pkl || exit 1
for n in net crop top40 croptex far net+crop net+top40 net+croptex net+far; do
  echo "== turning: $n"; timeout 600 python chain.py odo_$n.pkl $ASPEED links_train.csv out_$n.csv 2025_hungarian 2025_australian 2025_austrian | grep "every clip alone\|^joined drives"
done
