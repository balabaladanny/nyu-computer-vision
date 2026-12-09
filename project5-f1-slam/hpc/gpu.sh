#!/bin/bash
# NYU Burst, one A100: the Kaggle scripts ftfull.sh (train the backbone, train features, head on val) and ftval.sh
# (test features) with /kaggle paths moved to /scratch and both feature halves on the one GPU; then push to Kaggle.
USER=${USER:-$(id -un)}; W=/scratch/$USER/p5; cd $W/run
export KAGGLE_API_TOKEN=$(tr -d ' \n\r' < $HOME/.kaggle/access_token)
export PATH=/scratch/$USER/p4/env/bin:$W/ff/bin:$PATH HF_HOME=$W/hf TMPDIR=$W/tmp
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "no GPU on $(hostname)"; exit 0; }
mkdir lock 2>/dev/null || { echo "already running or done (rm -r run/lock to start again)"; exit 0; }
[ -f ftw.py ] || { kaggle kernels pull chuanjhongli/p5-geo -p nb && python -c "
import json
for c in json.load(open('nb/p5-geo.ipynb'))['cells']:
    s = ''.join(c['source'])
    if s.startswith('%%writefile'):
        open(s.split()[1], 'w').write(s.split('\n', 1)[1])" && cp ../ftval.sh . ; ls; }
sed -i "s#/kaggle/input#$W/in#g; s#/kaggle/tmp#$W/tmp#g; s#num_workers=2 if PART else 4#num_workers=5#; s#num_workers=4)#num_workers=10)#" *.py
sed -i "s#'-vsync', '0'#'-fps_mode', 'passthrough'#" features.py   # ffmpeg 9 here has no -vsync (same frames)
sed -i "s#CUDA_VISIBLE_DEVICES=\$g ##; s#/kaggle/tmp#$W/tmp#g" ftfull.sh ftval.sh
[ -f data/split.csv ] || { mkdir -p data && curl -sL https://huggingface.co/datasets/pxndey/csgy6643-p5/resolve/main/meta.tar.gz | tar xz -C data \
  && python -c "import pandas as pd; pd.read_csv('data/train_telemetry.csv').to_pickle('data/tel.pkl')" && python labels.py; }
echo "start $(date)"; bash ftfull.sh 2>&1 | tee head.txt; [ -f feat_train1.npy ] || exit 1
bash ftval.sh; [ -f feat_validation1.npy ] || exit 1
echo "features done $(date)"; bash ../push.sh
