"""Pilot helper (Kaggle CPU): where the car body is in the picture, and which car a clip was filmed from.
One frame per second of every pilot clip at 160x90. Body = pixels below row 50 that hardly change within a clip (the
road moves, the car does not) -> mask.npy [90,160] (True = scene, kept) and mask.png to look at. Car = k-means on the
body colours of a clip (3x4 grid, track mean removed so lighting does not decide) -> car.csv (clip_id, track, car).
Run: TRACKS=a,b python cars.py"""
import glob, os, subprocess
import numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from sklearn.cluster import KMeans

tr = pd.read_csv('data/train.csv', index_col='clip_id').track
files = [f for f in sorted(glob.glob('/kaggle/input/**/train_640/*.mp4', recursive=True))
         if tr.get(os.path.basename(f)[:-4]) in os.environ['TRACKS'].split(',')]
def read(f):
    """One clip -> mean change per second of every pixel [90,160], its median picture [90,160,3]."""
    c = np.frombuffer(subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', f, '-vf', "select='not(mod(n,25))',scale=160:90", '-vsync', '0',
                                      '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True).stdout, np.uint8).reshape(-1, 90, 160, 3).astype(np.float32)
    return np.abs(np.diff(c, axis=0)).mean((0, 3)), np.median(c, 0)


move, med = map(np.array, zip(*ThreadPoolExecutor(4).map(read, files)))                    # [clips,90,160], [clips,90,160,3]
move = move.mean(0)
mask = move > 0.5 * np.median(move[:50])
mask[:50] = True                                                                           # the top 200 of 360 rows are always kept
np.save('mask.npy', mask)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(15, 3)); ax[0].imshow(med[0] / 255); ax[1].imshow(move); ax[2].imshow(mask); fig.savefig('mask.png', dpi=80)
cells = [np.ix_(50 + a, b) for a in np.array_split(np.arange(40), 3) for b in np.array_split(np.arange(160), 4)]
grid = np.stack([(med[:, i, j] * ~mask[i, j][None, :, :, None]).sum((1, 2)) / max((~mask[i, j]).sum(), 1) for i, j in cells], 1).reshape(len(files), -1)
df = pd.DataFrame(dict(clip_id=[os.path.basename(f)[:-4] for f in files]))
df['track'] = tr[df.clip_id].to_numpy()
df['car'] = KMeans(10, n_init=10, random_state=0).fit_predict(grid - pd.DataFrame(grid).groupby(df.track).transform('mean').to_numpy())
df.to_csv('car.csv', index=False)
print(f'{len(df)} clips, kept share of the picture {mask.mean():.2f}, of the rows below 200 {mask[50:].mean():.2f}')
print(pd.crosstab(df.car, df.track))
