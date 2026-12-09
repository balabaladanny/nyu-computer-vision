#!/bin/bash
# NYU Burst, any node: tools + the 640-px clips (outputs of the Kaggle transcode notebooks) under /scratch/$USER/p5.
# Two nodes may run it at once (in/<notebook>.lock). After a cut: rmdir in/*.lock, run again; finished notebooks are skipped.
USER=${USER:-$(id -un)}; W=/scratch/$USER/p5; PY=/scratch/$USER/p4/env/bin; mkdir -p $W/in $W/tmp $W/run; cd $W
export KAGGLE_API_TOKEN=$(tr -d ' \n\r' < $HOME/.kaggle/access_token) TMPDIR=$W/tmp CONDA_PKGS_DIRS=$W/conda_pkgs
mkdir env.lock 2>/dev/null && ( $PY/python -c "import timm, scipy" 2>/dev/null || $PY/pip install -q --no-cache-dir timm scipy
  [ -x $W/ff/bin/ffprobe ] || /share/apps/pyenv/py3.9/bin/conda create -y -q -p $W/ff -c conda-forge ffmpeg ) > setup_env.log 2>&1 &
one() { [ -e in/$1/done ] || { mkdir in/$1.lock 2>/dev/null || exit 0; $PY/kaggle kernels output chuanjhongli/$1 -p in/$1 > in/$1.log 2>&1 && touch in/$1/done; rmdir in/$1.lock; }; echo "$1 $(find in/$1 -name '*.mp4' | wc -l) clips $(date +%T)"; }
export -f one; export PY
echo p5-tc-train-{0,1,2,3,4}{,b} p5-tc-val5-{0,2,3,4} p5-tc-val1{a,b,c,d,e} | tr ' ' '\n' | xargs -P 4 -I{} bash -c 'one {}'
wait
for s in train validation; do echo "$s: $(find in -path "*${s}_640*" -name '*.mp4' -printf '%f\n' | sort -u | wc -l) different clips"; done
du -sh in; tail -n 3 setup_env.log; $W/ff/bin/ffmpeg -version | head -1
