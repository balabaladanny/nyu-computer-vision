"""Stage 3 (Kaggle GPU): run a frozen DINOv2 once over every clip and cache the frame features.
Frames: every 5th frame of the 25 fps mp4 (5 fps), top 200 of 360 rows only (below that is car body, which would make
features match the team livery instead of the place). Output per split: feat_<split>.npy float16 [frames, 1536]
(CLS + mean patch token) and feat_<split>.csv (clip_id, first row, number of cached frames, frames in the 25 fps mp4:
the clip duration of the test clips has to come from that count).
Run: SPLIT=train N=500 python features.py     (N = number of clips, 0 = all)
Preprocessing choices to compare on a few tracks: EVERY (frame step), ROWS (top rows kept), COLS (middle columns kept),
H W (input size), TRACKS=a,b,
MASK=mask.npy (cars.py: the car body is painted mean grey instead of cut away; use with ROWS=360).
Two GPUs: CUDA_VISIBLE_DEVICES=0 PART=0 python features.py & CUDA_VISIBLE_DEVICES=1 PART=1 python features.py; wait"""
import glob, os, subprocess, time
import numpy as np, pandas as pd, timm, torch

SPLIT, N = os.environ.get('SPLIT', 'train'), int(os.environ.get('N', 0))
PART = os.environ.get('PART', '')                          # '0' or '1' = every other clip, for one GPU each
E = os.environ.get
EVERY, ROWS, COLS = int(E('EVERY', 5)), int(E('ROWS', 200)), int(E('COLS', 640))   # every 5th frame = 5 fps; top 200 of 360 rows, full width
H, W = int(E('H', 140)), int(E('W', 448))                  # 448x140 = 32x10 patches of 14 px
TRACKS, MASK = E('TRACKS'), E('MASK')                      # pilot: only the train clips of these tracks; car-body mask
MODEL = 'vit_base_patch14_reg4_dinov2.lvd142m'             # timm, Apache-2.0
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Clips(torch.utils.data.Dataset):
    def __init__(self, files): self.files = files
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        raw = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', self.files[i], '-vf',
                              f"select='not(mod(n,{EVERY}))',crop={COLS}:{ROWS}:{(640 - COLS) // 2}:0,scale={W}:{H}", '-vsync', '0',
                              '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True).stdout
        n25 = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=nb_frames',
                              '-of', 'csv=p=0', self.files[i]], capture_output=True, text=True).stdout.strip()
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(-1, H, W, 3), int(n25 or 0)


def main():
    files = sorted(glob.glob(f'/kaggle/input/**/{SPLIT}_640/*.mp4', recursive=True))[:N or None]
    if TRACKS:
        tr = pd.read_csv('data/train.csv', index_col='clip_id').track
        files = [f for f in files if tr.get(os.path.basename(f)[:-4]) in TRACKS.split(',')]
    files = files[int(PART)::2] if PART else files
    model = timm.create_model(MODEL, pretrained=True, img_size=(H, W)).eval().half().cuda()
    mean, std = [torch.tensor(v).view(1, 3, 1, 1).cuda() * 255 for v in (MEAN, STD)]
    loader = torch.utils.data.DataLoader(Clips(files), batch_size=16, num_workers=2 if PART else 4, collate_fn=lambda b: b)
    feats, counts, n25, t0 = [], [], [], time.time()
    keep = torch.nn.functional.interpolate(torch.from_numpy(np.load(MASK))[None, None].float(), (H, W)).cuda() > .5 if MASK else 1
    for k, pairs in enumerate(loader):
        batch, n25 = [p[0] for p in pairs], n25 + [p[1] for p in pairs]
        x = ((torch.cat(batch).cuda().permute(0, 3, 1, 2).float() - mean) / std * keep).half()
        with torch.no_grad():
            tok = torch.cat([model.forward_features(c) for c in x.split(256)])
        feats.append(torch.cat([tok[:, 0], tok[:, model.num_prefix_tokens:].mean(1)], 1).cpu().numpy())
        counts += [len(b) for b in batch]
        if k % 20 == 0:
            print(f'{len(counts)}/{len(files)} clips  {time.time() - t0:.0f}s', flush=True)
    np.save(f'feat_{SPLIT}{PART}.npy', np.concatenate(feats))
    pd.DataFrame(dict(clip_id=[os.path.basename(f)[:-4] for f in files], start=np.r_[0, np.cumsum(counts)[:-1]],
                      n=counts, frames=n25)).to_csv(f'feat_{SPLIT}{PART}.csv', index=False)
    print(f'DONE {len(files)} clips, {sum(counts)} frames, {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
