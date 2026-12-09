#!/bin/bash
# Job 58484 (v3.sh, DINOv3) was cancelled like 58455: idle GPU during the frame cache. Its cache is complete
# (tmp/rgb3.u8 + run/v3/ft.csv), so this is run/v3/ftfull.sh from its training line on, with the settings of v3.sh.
USER=${USER:-$(id -un)}; W=/scratch/$USER/p5; cd $W/run/v3 || exit 1
export PATH=/scratch/$USER/p4/env/bin:$W/ff/bin:$PATH HF_HOME=$W/hf TMPDIR=/tmp H=144
[ -d pylib ] && export PYTHONPATH=$PWD/pylib
[ "$(stat -c %s $W/tmp/rgb3.u8)" = 21626873856 ] && [ -f ft.csv ] || { echo "no full cache"; exit 1; }
sed -n '1,4p; /ftw.py train 2>&1 | grep/,$p' ftfull.sh > rest.sh; cat rest.sh
echo "start $(date)"; bash rest.sh 2>&1 | tee head.txt; echo "done $(date)"
