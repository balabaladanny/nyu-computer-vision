#!/bin/bash
# Features of the trained backbone -> private Kaggle dataset chuanjhongli/p5-ft-feat (input of the head notebooks).
USER=${USER:-$(id -un)}; W=/scratch/$USER/p5; cd $W/run; K=/scratch/$USER/p4/env/bin/kaggle
export KAGGLE_API_TOKEN=$(tr -d ' \n\r' < $HOME/.kaggle/access_token)
rm -rf push; mkdir push; ln feat_train?.npy feat_train?.csv feat_validation?.npy feat_validation?.csv ft.pt head.txt push/
echo '{"title": "p5-ft-feat", "id": "chuanjhongli/p5-ft-feat", "licenses": [{"name": "CC0-1.0"}]}' > push/dataset-metadata.json
$K datasets status chuanjhongli/p5-ft-feat >/dev/null 2>&1 && $K datasets version -p push -m "hpc $(date -u +%H:%M)" || $K datasets create -p push
echo "push exit $? $(date)"
