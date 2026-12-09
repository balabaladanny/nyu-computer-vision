#!/bin/bash
# Job 58455 was cancelled at the end of the 18 min frame cache: that stage is CPU only and an idle GPU is shut down
# here. The cache is complete (tmp/rgb1.u8 + run/ft.csv), so this is ftfull.sh from its training line on, then ftval.sh.
# The push to Kaggle is a separate CPU job (push.sbatch) for the same reason.
USER=${USER:-$(id -un)}; W=/scratch/$USER/p5; cd $W/run || exit 1
export PATH=/scratch/$USER/p4/env/bin:$W/ff/bin:$PATH HF_HOME=$W/hf TMPDIR=/tmp
[ "$(stat -c %s $W/tmp/rgb1.u8)" = 21026127360 ] && [ -f ft.csv ] || { echo "no full cache"; exit 1; }
sed -n '1,4p; /ftw.py train 2>&1 | grep/,$p' ftfull.sh > rest.sh; cat rest.sh
echo "start $(date)"; bash rest.sh 2>&1 | tee head.txt; [ -f feat_train1.npy ] || exit 1
bash ftval.sh; [ -f feat_validation1.npy ] || exit 1
echo "features done $(date)"
