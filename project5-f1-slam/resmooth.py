"""Seen tracks, decode of the head's frame outputs as one smooth path (frames.csv: clip_id, k, track, conf, pos, v, snd[, dur]).
The frame positions are noisy observations, the speed (0.25 head + 0.75 sound) gives the step between frames:
x = argmin sum w (x_k - pos_k)^2 + LAM sum (x_k+1 - x_k - step_k)^2, three rounds, frames more than 5 m off count less.
Run: python resmooth.py frames.csv out.csv   (scores when the clips are in train.csv)"""
import sys
import numpy as np, pandas as pd
from score import load_maps, load_truth, score, report, PATH_T, PCOLS

FPS, LAM, WS = 5, 30., .75
maps = load_maps()
truth, _ = load_truth()


def row(m, s):
    F = np.linspace(0, 1, len(m['s']))
    f = np.clip(np.interp(s, m['s'], F), 0, 1)
    return [f[0], max(f[1], f[0]), *np.stack([np.interp(f[2:], F, m['xy'][:, 0]), np.interp(f[2:], F, m['xy'][:, 1])], 1).ravel()]


fr = pd.read_csv(sys.argv[1])
if 'dur' not in fr:
    fr['dur'] = fr.clip_id.map(truth.duration_s)
rows = {}
for c, g in fr.groupby('clip_id', sort=False):
    dur, p, u = g.dur.iloc[0], g.pos.to_numpy(), ((1 - WS) * g.v + WS * g.snd).to_numpy()
    n, te, tq = len(p), np.r_[np.arange(len(p)) / FPS, dur], np.r_[0, dur, PATH_T * dur]
    step = (np.r_[u[1:], u[-1]] + u) / 2 * np.diff(te)                                 # metres to the next frame; the last one to the clip end
    K = LAM * (np.diag(np.r_[1, 2 * np.ones(n - 2), 1]) - np.diag(np.ones(n - 1), 1) - np.diag(np.ones(n - 1), -1))
    w = np.ones(n)
    for _ in range(3):
        x = np.linalg.solve(np.diag(w) + K, w * p + LAM * (np.r_[0, step[:-1]] - np.r_[step[:-1], 0]))
        w = 1 / np.maximum(np.abs(p - x) / 5, 1)
    rows[c] = [g.track.iloc[0], *row(maps[g.track.iloc[0]], np.interp(tq, te, np.r_[x, x[-1] + step[-1]])), g.conf.iloc[0]]
pred = pd.DataFrame.from_dict(rows, orient='index', columns=['track', 'fraction_start', 'fraction_end'] + PCOLS + ['conf']).rename_axis('clip_id')
pred.to_csv(sys.argv[2])
print('clips', len(pred))
if pred.index.isin(truth.index).all():
    report(score(pred, truth.loc[pred.index], maps), 'smooth decode')
