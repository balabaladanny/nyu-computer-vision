#!/bin/bash
# span/t/sp.sh (5 m bins + 5-14 s windows, self-training on the test clips) on the fine-tuned features, then
# span/t/merge.py onto the redecoded base rows. bash spt.sh 2 = DINOv2 (k/, s2/), 3 = DINOv3 (k3/, s3/) -> sp$1/out.csv
USER=${USER:-$(id -un)}; W=/scratch/$USER/p5; K=$W/k${1/2/}; export PATH=/scratch/$USER/p4/env/bin:$PATH TMPDIR=/tmp
mkdir -p $W/sp$1 && cd $W/sp$1 || exit 1
cp $W/run/{score,locate,labels,loc_head}.py $W/src/redecode.py $W/spt/{sp.sh,merge.py} . && cp -r $W/run/data . || exit 1
sed -i "s#$W/in#/kaggle/input#g" loc_head.py && patch loc_head.py $W/spt/vwin.patch || exit 1
sed -i "s#$W/in#$K#g; s#/kaggle/input#$K#g" *.py *.sh; sed -i "s#export CUDA_VISIBLE_DEVICES=[01]; ##" sp.sh
bash sp.sh 2>&1 | tee sp.txt; [ -f ft_vwin.csv.gz ] || exit 1
python merge.py ft_bin5.csv.gz ft_vwin.csv.gz $W/s$1/rd_base.csv out.csv; echo "done $(date)"
