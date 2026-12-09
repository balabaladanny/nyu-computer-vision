#!/bin/bash
# DINOv3 instead of DINOv2, everything else as the full run: ftfull.sh (train the backbone on the train fold, train
# features, head on val_seen / val_unseen) in a fresh copy v3/ of the run folder. No test features: only the two
# val lines are wanted (v3/head.txt), to set beside the DINOv2 lines of run/head.txt.
# Run from /scratch/$USER/p5/run after its features are done (PATH with torch / timm / ffmpeg as in gpu.sh).
set -e
mkdir v3; cp score.py locate.py labels.py features.py loc_head.py ftw.py featw.py ftfull.sh v3/; ln -s ../data v3/data; cd v3
python -c "import timm; timm.create_model('vit_base_patch16_dinov3.lvd1689m')" 2>/dev/null \
  || { pip install -q --no-deps --target pylib -U timm; export PYTHONPATH=$PWD/pylib; }   # DINOv3 needs a newer timm: kept in this folder
python -c "import timm; print('timm', timm.__version__)"
sed -i "s#vit_base_patch14_reg4_dinov2.lvd142m#vit_base_patch16_dinov3.lvd1689m#" features.py
sed -i "s#rgb1.u8#rgb3.u8#" ftw.py ftfull.sh               # own frame cache: 144 rows, not the 140 of the DINOv2 run
grep -c "dinov3" features.py; grep -c "rgb3.u8" ftw.py ftfull.sh
export H=144                                               # 9 rows of 16 px patches (DINOv2: 10 rows of 14 px)
echo "start $(date)"; bash ftfull.sh 2>&1 | tee head.txt; echo "done $(date)"
