#!/bin/bash
# C2 on the car-held-out fold (hc/data/split.csv): the whole chain with the held cars never seen, for one way of cutting
# the picture: backbone training (ftw.py), train features (featw.py), head, second decode -> c2<name>/val.txt.
# bash c2.sh base H=144   |   bash c2.sh ta ROWS=160 COLS=346 H=112 W=240   (the TA's crop: top 160 rows, middle 54%)
USER=${USER:-$(id -un)}; W=/scratch/$USER/p5; D=$W/c2$1; shift
export PATH=/scratch/$USER/p4/env/bin:$W/ff/bin:$PATH HF_HOME=$W/hf TMPDIR=/tmp "$@"
mkdir -p $D/k/feat && cd $D && cp $W/run/v3/{score,locate,labels,features,loc_head,ftw,featw}.py . && cp -r $W/hc/data . || exit 1
grep -q ",x$" data/split.csv || exit 1
sed -i "s#$W/tmp/rgb3.u8#$D/rgb.u8#" ftw.py
echo "start $(date) $@"; timeout 3000 python ftw.py cache | tail -1
timeout 5400 python -u ftw.py train 2>&1 | grep "000/\|DONE\|Error"; rm -f rgb.u8; [ -f ft.pt ] || exit 1
SPLIT=train timeout 5400 python featw.py | tail -1; [ -f feat_train.npy ] || exit 1
ln -f feat_train.* k/feat/ && cp -al $W/k3/p5-audio k/ && cp $W/src/* . || exit 1
sed -i "s#$W/in#$D/k#g; s#/kaggle/input#$D/k#g" *.py *.sh
sed -i "s#export CUDA_VISIBLE_DEVICES=[01]; ##; s#for r in 1 2#for r in#; s#timeout [0-9]*#timeout 9000#g; /go t;/,/t.txt 2>&1 &/d" self2.sh
bash self2.sh 2>&1 | tee self.txt; echo "c2 done $(date)"
