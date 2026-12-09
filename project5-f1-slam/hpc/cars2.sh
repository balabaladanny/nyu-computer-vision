#!/bin/bash
# CPU job: car clusters of train AND test clips together (cars.py; test clips take the track of the submitted answer) -> hc2/car.csv
USER=${USER:-$(id -un)}; W=/scratch/$USER/p5; export PATH=/scratch/$USER/p4/env/bin:$W/ff/bin:$PATH TMPDIR=/tmp
mkdir -p $W/hc2 && cd $W/hc2 && cp $W/hold/cars.py . && cp -r $W/run/data . || exit 1
sed -i "s#/kaggle/input/\*\*/train_640#$W/in/tc/*_640#; s#ThreadPoolExecutor(4)#ThreadPoolExecutor(16)#; s/'-vsync', '0'/'-fps_mode', 'passthrough'/; /matplotlib/d; /fig, ax/d; s#^tr = .*#tr = pd.concat([pd.read_csv('data/train.csv', index_col='clip_id').track, pd.read_csv('$W/sp3/out.csv', index_col=0).track])#" cars.py
grep -n "^tr = \|_640" cars.py
TRACKS=$(python -c "import pandas as pd; print(','.join(pd.read_csv('$W/sp3/out.csv').track.unique()))") python cars.py > cars.txt; tail -n 14 cars.txt; echo "cars2 done $(date)"
