# Turning pilot 2: every input tried so far drifts 10.3 deg, so change the target instead: add a loss on the heading
# summed over the window (CUM), and train on longer windows (WIN). Same clips and 256x144 cache as steer.sh (plain: 0.6644).
exec < /dev/null                                   # ffmpeg under `timeout` stops for good if it can read the terminal
export H=144 W=256
N_TRAIN=2500 N_SEEN=0 N_UNSEEN=600 timeout 3000 python -u odo_cache.py 2>&1 | tail -2; ls -la odo.csv || exit 1
run() {   # run <gpu> <env...>: train + score in its own folder
  g=$1; shift; d=$(echo "$@" | tr -d ' ='); mkdir $d; cd $d; ln -s ../data ../odo.csv ../*.py .
  env "$@" CUDA_VISIBLE_DEVICES=$g timeout 3300 python odo_train.py 2>&1 | grep "odometry\|distance error" > log
  cd ..; echo "== $@"; cat $d/log
}
(run 0 CUM=0.1; run 0 CUM=0.5) &
(run 1 WIN=96 CUM=0.1; run 1 WIN=96) &
wait
