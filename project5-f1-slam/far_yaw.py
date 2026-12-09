"""Pilot (TA codelab, Part 3): turning read from optical flow on far pixels, against the odometry net.
Pass 1 (GPU): one frame per second -> Depth Anything V2 Small -> car = static in the clip AND near; far = the farthest
35% of the non-car pixels above row 300. Pass 2 (CPU): DIS flow between 12.5 fps frames at 640x360; the turning of a
step is arctan(median sideways flow / focal) over a region: crop (TA's fixed box), top40 (rows < 144), croptex
(textured pixels of the box), far (far and textured, needs the depth). The gain of each region is fitted on train clips.
Scored on the held-out tracks: correlation with the true turning per 80 ms step, heading error at the end of the clip,
and each turning (alone / averaged with the net's) is written as odo_<name>.pkl for chain.py.
Run: python far_yaw.py odo_pred_val_unseen.pkl"""
import glob, os, subprocess, sys
import cv2, numpy as np, pandas as pd, torch
from transformers import pipeline

F, N_FIT = 980 * 640 / 1920, 8 if os.environ.get('SMOKE') else 600        # SMOKE=1: 8 + 8 clips, to see the whole script run
BOX, TOP = np.zeros((2, 360, 640), bool)
BOX[:160, 146:493], TOP[:144] = True, True                                         # TA box = rows 0-480, cols 440-1480 of 1080p
odo = pd.read_pickle(sys.argv[1])
have = {os.path.basename(f)[:-4]: f for f in glob.glob('/kaggle/input/**/train_640/*.mp4', recursive=True)}
split, lab = pd.read_csv('data/split.csv', index_col=0), np.load('data/labels.npz')
lstart = dict(zip(lab['clip_id'], zip(lab['start'], lab['n'])))
val = [c for c in odo if c in have][:N_FIT if N_FIT == 8 else None]
ids = val + list(split[(split.fold == 'train') & split.index.isin(have)].sample(N_FIT, random_state=4699).index)
print(len(val), 'held-out clips,', len(ids) - len(val), 'train clips for the gain', flush=True)


def video(c, every, fmt, ch):
    raw = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', have[c], '-vf', f"select='not(mod(n,{every}))'", '-vsync', '0',
                          '-f', 'rawvideo', '-pix_fmt', fmt, '-'], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 360, 640, *ch)


def true_turn(c, n):                                        # 25 fps labels -> 80 ms steps
    s, m = lstart[c]
    y = lab['dth'][s:s + m][:2 * n]
    return np.pad(y, (0, 2 * n - len(y))).reshape(n, 2).sum(1)


depth = pipeline('depth-estimation', model='depth-anything/Depth-Anything-V2-Small-hf', device=0)
FAR, share = {}, []
from PIL import Image
for k, fr in enumerate(torch.utils.data.DataLoader(ids, batch_size=None, num_workers=4, collate_fn=lambda c: video(c, 25, 'rgb24', (3,)))):
    d = torch.stack([o['predicted_depth'].squeeze().cpu() for o in depth([Image.fromarray(f) for f in fr], batch_size=16)])
    d = torch.nn.functional.interpolate(d[:, None], (360, 640), mode='bilinear')[:, 0].numpy()
    lo, hi = np.percentile(d, [1, 99], axis=(1, 2), keepdims=True)
    d = np.clip((d - lo) / (hi - lo + 1e-6), 0, 1)                                 # inverse depth, 1 = near
    car = ((fr.astype(np.float32).std(0).mean(-1) < 10) & (np.median(d, 0) > .55)).astype(np.uint8)
    car = cv2.morphologyEx(cv2.morphologyEx(car, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)) > 0
    cand = ~car & (np.arange(360)[:, None] < 300)
    FAR[ids[k]] = np.stack([(cand & (x < np.quantile(x[cand], .35)))[::2, ::2] for x in d])   # [seconds, 180, 320]
    share.append([car.mean(), car[:160].mean(), (car & BOX).sum() / BOX.sum()])
    if k % 300 == 0:
        print(f'depth {k}/{len(ids)}', flush=True)
print('car share of the picture / of the top 160 rows / of the TA box: median', np.median(share, 0).round(3), '90%', np.quantile(share, .9, 0).round(3), flush=True)
del depth


def turns(c):
    """Clip -> turning per 80 ms step [steps, 4 regions] (rad, left = +)."""
    g, far, dis, out = video(c, 2, 'gray', ()), FAR[c], cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST), []
    for i in range(len(g) - 1):
        u = dis.calc(g[i], g[i + 1], None)[..., 0]
        tex = np.abs(cv2.Sobel(g[i], cv2.CV_32F, 1, 0, ksize=3)) > 20
        fm = far[min(2 * i // 25, len(far) - 1)].repeat(2, 0).repeat(2, 1) & tex
        out.append([np.median(u[m]) if m.sum() > 50 else np.median(u[BOX]) for m in (BOX, TOP, BOX & tex, fm)])
    return np.arctan(np.array(out) / F)


NAMES = ['crop', 'top40', 'croptex', 'far']
cv2.setNumThreads(1)
T = {}
for k, t in enumerate(torch.utils.data.DataLoader(ids, batch_size=None, num_workers=4, collate_fn=turns)):
    n = len(odo[ids[k]]) if ids[k] in odo else len(t)
    T[ids[k]] = np.pad(t, ((0, max(n - len(t), 0)), (0, 0)), 'edge')[:n]
    if k % 300 == 0:
        print(f'flow {k}/{len(ids)}', flush=True)
fit = ids[len(val):]
x, y = np.concatenate([T[c] for c in fit]), np.concatenate([true_turn(c, len(T[c])) for c in fit])
gain = np.array([np.polyfit(x[:, j], y, 1)[0] for j in range(4)])                  # true = gain * flow turning
print('gain fitted on train clips (true / flow):', dict(zip(NAMES, gain.round(3))))
Y = {c: true_turn(c, len(odo[c])) for c in val}
src = {'net': {c: odo[c][:, 1] for c in val}, **{n: {c: T[c][:, j] * gain[j] for c in val} for j, n in enumerate(NAMES)}}
src.update({f'net+{n}': {c: (src['net'][c] + src[n][c]) / 2 for c in val} for n in NAMES})
for name, s in src.items():
    r = np.corrcoef(np.concatenate([s[c] for c in val]), np.concatenate([Y[c] for c in val]))[0, 1]
    end = np.degrees([abs(s[c].sum() - Y[c].sum()) for c in val])
    drift = np.degrees([np.abs(np.cumsum(s[c]) - np.cumsum(Y[c])).mean() for c in val])
    print(f'{name:<12} r per step {r:.3f}   heading error at the end: median {np.median(end):5.1f} deg, 90% {np.quantile(end, .9):5.1f}   mean drift {drift.mean():5.1f} deg', flush=True)
    pd.to_pickle({c: np.stack([odo[c][:, 0], s[c]], 1).astype('f4') for c in val}, f'odo_{name}.pkl')
pd.to_pickle(T, 'flow_turn.pkl')
