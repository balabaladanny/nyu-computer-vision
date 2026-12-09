#!/bin/bash
# GPU job after holda.sh: the val half of self2.sh on the car-held-out fold (fine-tuned DINOv3 features) -> hc/val.txt:
# head trained without the held cars, scored on them; then one round of self-training on those clips, scored again.
USER=${USER:-$(id -un)}; W=/scratch/$USER/p5; K=$W/k3; export PATH=/scratch/$USER/p4/env/bin:$PATH TMPDIR=/tmp
cd $W/hc && grep -q ",x$" data/split.csv || exit 1
sed -i "s#$W/in#$K#g; s#/kaggle/input#$K#g" *.py *.sh
sed -i "s#export CUDA_VISIBLE_DEVICES=[01]; ##; s#for r in 1 2#for r in 1#; s#timeout [0-9]*#timeout 9000#g; /go t;/,/t.txt 2>&1 &/d" self2.sh
bash self2.sh 2>&1 | tee self.txt; echo "hold done $(date)"
