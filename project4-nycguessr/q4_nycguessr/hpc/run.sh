#!/bin/bash
# NYU Burst: environment + data + one fine-tuning run, everything under /scratch (nothing installed into $HOME).
# usage: bash run.sh <backbone> <epochs> <suffix> [size]      e.g.  bash run.sh sclipfull 6 _s448 448
W=/scratch/$USER/p4; mkdir -p $W/out $W/data $W/tmp $W/nb; cd $W
export HF_HOME=$W/hf TMPDIR=$W/tmp CONDA_PKGS_DIRS=$W/conda_pkgs PY=$W/env/bin
export KAGGLE_API_TOKEN=$(tr -d ' \n\r' < $HOME/.kaggle/access_token)
# the node's own Python is 3.9; the Kaggle CLI that accepts access tokens needs 3.11
[ -x $PY/python ] || /share/apps/pyenv/py3.9/bin/conda create -y -q -p $W/env python=3.11 pip > setup_env.log 2>&1
[ -x $PY/kaggle ] || $PY/pip install -q --no-cache-dir "kaggle>=1.8" >> setup_env.log 2>&1
( $PY/python -c "import torch, transformers, sklearn, pandas, PIL" 2>/dev/null || $PY/pip install -q --no-cache-dir torch torchvision transformers pandas scikit-learn pillow ) >> setup_env.log 2>&1 &
( [ -f data/train.csv ] || { $PY/kaggle competitions download -c nycguessr-cs-gy-6643-fall-26 -p data && cd data && unzip -q -o nycguessr-cs-gy-6643-fall-26.zip && rm nycguessr-cs-gy-6643-fall-26.zip; } ) > setup_data.log 2>&1 &
( { [ -f nb/notebook9b220c38aa.ipynb ] || $PY/kaggle kernels pull chuanjhongli/notebook9b220c38aa -p nb; } && $PY/python patch.py ) > setup_code.log 2>&1 &
wait
ls data | head -5; ls -la p4_ft.py; $PY/python -c "import torch, transformers; print(torch.__version__, transformers.__version__)"
nvidia-smi --query-gpu=name,memory.total --format=csv || { echo "no GPU on this node: setup only"; exit 0; }
P4_CROP=${6:-1} P4_INFER=${7:-} P4_SEED=${5:-0} P4_BACKBONE=$1 P4_EPOCHS=$2 P4_SUFFIX=$3 P4_SIZE=$4 P4_ROOT=$W/data P4_OUT=$W/out $PY/python -u p4_ft.py > out/log_$1$3.txt 2>&1
echo finished $1$3
# every finished model is sent to the Kaggle dataset at once (one push at a time)
flock push.lock bash push.sh > push_$1$3.log 2>&1
