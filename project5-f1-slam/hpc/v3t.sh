#!/bin/bash
# DINOv3 on the test clips: features with run/v3/ft.pt (ftval.sh, in run/v3), then the seen-track stages exactly as
# down.sh but on the v3 features (inputs k3/, work dir s3/): val.txt, rd_base.csv, rd1_test.csv, base_test.csv.
USER=${USER:-$(id -un)}; W=/scratch/$USER/p5; K=$W/k3
export PATH=/scratch/$USER/p4/env/bin:$W/ff/bin:$PATH HF_HOME=$W/hf TMPDIR=/tmp
cd $W/run/v3 && H=144 bash ../ftval.sh; [ -f feat_validation1.npy ] || exit 1; echo "features done $(date)"
mkdir -p $K/feat $W/s3 && cp -aln $W/k/p5-audio $W/k/p5-submit $K/ && ln -f feat_*.npy feat_*.csv $K/feat/ && cd $W/s3 || exit 1
cp $W/run/{score,locate,labels,loc_head}.py $W/src/* . && cp -r $W/run/data . || exit 1
sed -i "s#$W/in#$K#g; s#/kaggle/input#$K#g" *.py *.sh
sed -i "s#export CUDA_VISIBLE_DEVICES=[01]; ##; s#for r in 1 2#for r in 1#; s#timeout [0-9]*#timeout 9000#g" self2.sh
bash self2.sh 2>&1 | tee self.txt; echo "stage 2 done $(date)"
