#!/bin/bash
# CPU job: car cluster of every train clip (cars.py on all tracks), then hold.py -> hc/data/split.csv with a car-held-out val_seen.
USER=${USER:-$(id -un)}; W=/scratch/$USER/p5; export PATH=/scratch/$USER/p4/env/bin:$W/ff/bin:$PATH TMPDIR=/tmp
python -c 'import sklearn' || pip install -q scikit-learn || exit 1
mkdir -p $W/hc && cd $W/hc || exit 1
cp $W/run/{score,locate,labels,loc_head}.py $W/src/* $W/hold/{cars,hold}.py . && cp -r $W/run/data . || exit 1
sed -i "s#/kaggle/input#$W/in#; s#ThreadPoolExecutor(4)#ThreadPoolExecutor(16)#; s/'-vsync', '0'/'-fps_mode', 'passthrough'/; /matplotlib/d; /fig, ax/d" cars.py
TRACKS=$(python -c "import pandas as pd; print(','.join(pd.read_csv('data/train.csv').track.unique()))") python cars.py > cars.txt && python hold.py || exit 1; echo "cars done $(date)"
