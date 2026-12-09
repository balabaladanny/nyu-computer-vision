"""Retrieval branch, stage 1 (CPU): one MegaLoc place descriptor (8448-d, pretrained, nothing trained here) per frame at
2.5 frames/s, top 160 rows of the 640x360 picture (no car body) at 644x154. One array task does every NPART-th clip.
SET=held: clips of the car-held-out split (database = its train fold, queries = held cars); SET=test: all train + test clips.
python vpr_feat.py out_dir   -> out_dir/f_<task>.npy [frames, 8448] float16, f_<task>.csv (clip_id, k; time = k / 2.5 s)"""
import glob, os, subprocess, sys, time
import numpy as np, pandas as pd, torch

R, H, W = '/scratch/cl8806/p5', 154, 644
PART, NPART = int(os.environ.get('SLURM_ARRAY_TASK_ID', 0)), int(os.environ.get('NPART', 1))
mp4 = {os.path.basename(f)[:-4]: f for f in glob.glob(f'{R}/in/tc/*_640/*.mp4')}
hc = pd.read_csv(f'{R}/pred/hc_split.csv')
ids = sorted(hc.clip_id[hc.fold.isin(['train', 'val_seen'])]) if os.environ.get('SET', 'held') == 'held' else sorted(mp4)
ids = [c for c in ids if c in mp4][PART::NPART]
model = torch.hub.load('gmberton/MegaLoc', 'get_trained_model').eval()
mean, std = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
feats, rows, t0 = [], [], time.time()
for i, c in enumerate(ids):
    raw = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', mp4[c], '-vf', f'fps=2.5,crop=640:160:0:0,scale={W}:{H}', '-f', 'rawvideo',
                          '-pix_fmt', 'rgb24', '-'], capture_output=True).stdout
    x = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(-1, H, W, 3).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad():
        feats.append(model((x - mean) / std).numpy().astype('f2'))
    rows += [(c, k) for k in range(len(x))]
    if i % 50 == 0: print(PART, i, len(ids), len(rows), feats[-1].shape, f'{time.time() - t0:.0f}s', flush=True)
np.save(f'{sys.argv[1]}/f_{PART}.npy', np.concatenate(feats)); pd.DataFrame(rows, columns=['clip_id', 'k']).to_csv(f'{sys.argv[1]}/f_{PART}.csv', index=False)
print('done', PART, len(rows), f'{time.time() - t0:.0f}s', flush=True)
