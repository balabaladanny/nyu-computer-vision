#!/bin/bash
# Local Cellpose 3 (cyto3 fine-tuning) models whose test masks feed registration methods A-D only.
# Environment used: Python venv with cellpose 3.1.1.1, torch 2.2.2, numpy 1.26.4 (Apple M1 Pro, MPS).
# Run from the project root (same layout as handin/, data/ present). GPU training is not bit-reproducible, so the
# exact masks used for the submission are provided in cache/ (iv_v2_test, ex_v2_test_c-1, ex_v3_test_c-1, ex_v3_test_c-1_aug, ex_v3_prob_test).
set -e
python segmentation/cellpose3/train_cellpose.py --which invivo --name iv_v2 --epochs 300 --lr 0.002
python segmentation/cellpose3/train_cellpose.py --which exvivo_tiles --name ex_v2 --epochs 100 --nimg 300 --lr 0.002
python segmentation/cellpose3/train_cellpose.py --which exvivo_tiles --name ex_v3 --epochs 150 --nimg 300 --lr 0.001 --pretrained models/models/ex_v2
python segmentation/cellpose3/predict_cellpose.py --model models/models/iv_v2 --which invivo --split test --out cache/iv_v2_test
python segmentation/cellpose3/predict_cellpose.py --model models/models/ex_v2 --which exvivo --split test --cellprob -1 --out cache/ex_v2_test_c-1
python segmentation/cellpose3/predict_cellpose.py --model models/models/ex_v3 --which exvivo --split test --cellprob -1 --augment --out cache/ex_v3_test_c-1_aug
python segmentation/cellpose3/predict_cellpose.py --model models/models/ex_v3 --which exvivo --split test --cellprob -1 --out cache/ex_v3_test_c-1 --save-prob cache/ex_v3_prob_test
