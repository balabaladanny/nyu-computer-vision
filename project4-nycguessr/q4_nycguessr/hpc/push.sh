#!/bin/bash
# Push finished HPC outputs (everything except the 1.2 GB checkpoints) to a private Kaggle dataset so the fusion notebook can read them.
W=/scratch/$USER/p4; cd $W
export KAGGLE_API_TOKEN=$(tr -d ' \n\r' < $HOME/.kaggle/access_token)
rm -rf push; mkdir push
for t in $(ls out | sed -n 's/^p4_ft_\(.*\)_f0_test.npz$/\1/p'); do cp out/p4_ft_${t}_f0_*.npz out/*${t}*.csv push/ 2>/dev/null; done
# cell centres of every model (k-means differs between machines, the fusion needs them); taken from the checkpoint, every run has its own
for t in $(ls out | sed -n 's/^p4_ft_\(.*\)_f0_test.npz$/\1/p'); do
  [ -f out/p4_ft_${t}_f0_cen.npy ] || env/bin/python -c "import torch, numpy as np, sys; np.save('out/p4_ft_%s_f0_cen.npy' % sys.argv[1], np.asarray(torch.load('out/p4_ft_%s_f0.pt' % sys.argv[1], map_location='cpu', weights_only=False, mmap=True)['cen'], dtype=np.float32))" $t
  cp out/p4_ft_${t}_f0_cen.npy push/ 2>/dev/null
done
echo '{"title": "p4-hpc-e9f", "id": "chuanjhongli/p4-hpc-e9f", "licenses": [{"name": "CC0-1.0"}]}' > push/dataset-metadata.json
env/bin/kaggle datasets version -p push -m "hpc outputs $(date -u +%H:%M)" 2>&1 | tail -n 3 | grep -q -i "error\|not found\|404\|403" && env/bin/kaggle datasets create -p push 2>&1 | tail -n 3
