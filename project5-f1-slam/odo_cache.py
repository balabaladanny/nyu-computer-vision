"""Stage 5a (Kaggle): cache the odometry input for a subset of clips, once.
For every 12.5 Hz step it keeps the frame pair (2k, 2k+1) of the 25 fps video, 40 ms apart:
  /kaggle/tmp/gray.u8   uint8   [pairs, 2, 90, 160]   the two frames, grayscale (raw bytes, read back with np.memmap)
  odo.csv   clip_id, start, n (pairs per clip)
(RAFT optical flow was tried as input on 2,000 clips: 0.541 vs 0.560 for these gray pairs on held-out tracks, at 5x the cost.)
Run: N_TRAIN=3000 N_SEEN=300 N_UNSEEN=600 python odo_cache.py"""
import glob, os, subprocess, time
import numpy as np, pandas as pd, torch

N = dict(train=int(os.environ.get('N_TRAIN', 3000)), val_seen=int(os.environ.get('N_SEEN', 300)),
         val_unseen=int(os.environ.get('N_UNSEEN', 600)))
H, W, ROWS = int(os.environ.get('H', 90)), int(os.environ.get('W', 160)), int(os.environ.get('ROWS', 360))   # input size; top rows kept
GRAY = f'/kaggle/tmp/gray{W}x{H}.u8'


def frames(path):
    raw = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', path, '-vf', f'crop=640:{ROWS}:0:0,scale={W}:{H}', '-f', 'rawvideo',
                          '-pix_fmt', 'gray', '-'], capture_output=True).stdout
    x = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(-1, H, W)
    return x[:len(x) // 2 * 2].view(-1, 2, H, W)


if __name__ == '__main__':
    have = {os.path.basename(f)[:-4]: f for f in glob.glob('/kaggle/input/**/train_640/*.mp4', recursive=True)}
    split = pd.read_csv('data/split.csv', index_col=0)
    split = split[split.index.isin(have)]
    ids = np.concatenate([split[split.fold == f].sample(min(n, (split.fold == f).sum()), random_state=4699).index for f, n in N.items()])
    print(len(have), 'videos,', len(ids), 'clips to cache', flush=True)
    loader = torch.utils.data.DataLoader([have[c] for c in ids], batch_size=None, num_workers=4, collate_fn=frames)
    counts, t0 = [], time.time()
    os.makedirs('/kaggle/tmp', exist_ok=True)
    with open(GRAY, 'wb') as out:
        for k, x in enumerate(loader):
            out.write(x.numpy().tobytes()), counts.append(len(x))
            if k % 200 == 0:
                print(f'{k}/{len(ids)} clips  {time.time() - t0:.0f}s', flush=True)
    pd.DataFrame(dict(clip_id=ids, start=np.r_[0, np.cumsum(counts)[:-1]], n=counts)).to_csv('odo.csv', index=False)
    print(f'DONE {len(ids)} clips, {sum(counts)} pairs, {time.time() - t0:.0f}s')
