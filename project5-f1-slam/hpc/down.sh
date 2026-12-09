#!/bin/bash
# NYU Burst, one A100, after gpu.sh: the seen-track stages on the new features with the unchanged scripts = self2.sh, round 1 only:
# head -> self-training -> redecode.py; val_seen scored (val.txt), test -> rd_base.csv, rd1_test.csv, base_test.csv.
# Inputs under k/: feat/ (links to run/feat_*), p5-audio/aspeed.pkl. (New tracks = chain.sh on Kaggle with the pushed features.)
USER=${USER:-$(id -un)}; W=/scratch/$USER/p5; K=$W/k; export PATH=/scratch/$USER/p4/env/bin:$PATH TMPDIR=/tmp
mkdir -p $K/feat $W/s2 && ln -f $W/run/feat_*.npy $W/run/feat_*.csv $K/feat/ && cd $W/s2 || exit 1
cp $W/run/{score,locate,labels,loc_head}.py $W/src/* . && cp -r $W/run/data . || exit 1
sed -i "s#$W/in#$K#g; s#/kaggle/input#$K#g" *.py *.sh
sed -i "s#export CUDA_VISIBLE_DEVICES=[01]; ##; s#for r in 1 2#for r in 1#; s#timeout [0-9]*#timeout 9000#g" self2.sh   # both halves share the one GPU
bash self2.sh 2>&1 | tee self.txt; echo "stage 2 done $(date)"
