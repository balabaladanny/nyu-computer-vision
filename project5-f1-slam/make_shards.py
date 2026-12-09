"""Write one Kaggle notebook per transcode job (shards/<name>.ipynb). Each tar is cut into equal byte ranges.
train: 25 ranges. The first runs (p5-tc-train-0..4) died after an hour with ranges 5k, 5k+1 done; the 'b' jobs redo 5k+2..5k+4.
validation: 5 jobs of one fifth each; fifth 1 downloaded at 1 MB/s and hung, so it is redone as 5 smaller jobs (tc_val_1a..1e)."""
import os, subprocess

os.makedirs('shards', exist_ok=True)
jobs = [(f'tc_train_{k}b', 'train', 5 * k + 2, 5 * k + 5, 25) for k in range(5)] \
     + [(f'tc_val_{k}', 'validation', k, k + 1, 5) for k in range(5)] \
     + [(f'tc_val_1{c}', 'validation', 5 + j, 6 + j, 25) for j, c in enumerate('abcde')]
for name, split, a, b, n in jobs:
    subprocess.run(['python', 'make_nb.py', f'shards/{name}.ipynb', 'transcode.py', '--',
                    f'SPLIT={split} SHARD={a} SHARD_END={b} SHARDS={n} python transcode.py'], check=True)
