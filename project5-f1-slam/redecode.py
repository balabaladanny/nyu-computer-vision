"""Seen tracks, second decode of the head's frame outputs (frames.csv from loc_head.py: clip_id, k, track, conf, pos, v, snd, dur).
The lap fraction moves at the car's speed times a factor that depends on the place (the racing line is shorter or longer than
the map's centre line): the factor is learned per track and 1/500 of a lap from the training telemetry and applied to the
sound speed. Speed = 0.8 sound speed x factor + 0.2 head speed (rescaled to the same mean); its scale fitted to the frame
positions (least squares, frames far off the line dropped, 3 rounds) is trusted only half (LAM). What is left, position - distance, is smoothed over time (Gaussian, TAU seconds,
around its median, cut at +-CLIP m) and added back: the frame positions correct the slow drift of the integrated speed.
Run: python redecode.py frames.csv out.csv [frames_out.csv]   (scores when the clips are in train.csv; FINAL=1: factor from every labelled clip)"""
import os, sys
import numpy as np, pandas as pd
from score import load_maps, load_truth, score, report, PATH_T, PCOLS

FPS, NB, WV, LAM, TAU, CLIP, FINAL = 5, 500, .2, .5, 2., 15., bool(os.environ.get('FINAL'))
maps = load_maps()
truth, tel = load_truth()
split = pd.read_csv('data/split.csv', index_col=0)


def row(m, s):
    F = np.linspace(0, 1, len(m['s']))
    f = np.clip(np.interp(s, m['s'], F), 0, 1)
    return [f[0], max(f[1], f[0]), *np.stack([np.interp(f[2:], F, m['xy'][:, 0]), np.interp(f[2:], F, m['xy'][:, 1])], 1).ravel()]


def slope(D, pos):
    w = np.ones(len(D), bool)
    for _ in range(3):
        a, b = np.polyfit(D[w], pos[w], 1)
        r = np.abs(pos - a * D - b)
        w = r <= max(15, np.median(r) * 2.5)
        if w.sum() < 5:
            return a
    return np.polyfit(D[w], pos[w], 1)[0]


tel = tel[tel.clip_id.map(split.fold).notna() if FINAL else tel.clip_id.map(split.fold) == 'train']
track = tel.clip_id.map(truth.track)
ms = tel.groupby('clip_id', sort=False).track_fraction.transform(lambda f: np.gradient(f.to_numpy())) * 50 * track.map(lambda k: maps[k]['L'])
key = [track, np.minimum((tel.track_fraction * NB).astype(int), NB - 1)]
factor = ms.groupby(key).sum() / tel.speed_mps.groupby(key).sum()                       # lap metres per metre driven, by place

fr = pd.read_csv(sys.argv[1])
if 'dur' not in fr:
    fr['dur'] = fr.clip_id.map(truth.duration_s)
place = np.minimum((fr.pos / fr.track.map(lambda k: maps[k]['L']) * NB).astype(int).clip(0), NB - 1)
fr['sr'] = fr.snd * factor.reindex(pd.MultiIndex.from_arrays([fr.track, place])).fillna(1).to_numpy()
fr['u'] = WV * fr.v * fr.sr.sum() / fr.v.sum() + (1 - WV) * fr.sr
rows, fracs = {}, []
for c, g in fr.groupby('clip_id', sort=False):
    m, dur, p, u = maps[g.track.iloc[0]], g.dur.iloc[0], g.pos.to_numpy(), g.u.to_numpy()
    t = np.arange(len(p)) / FPS
    tq = np.r_[0, dur, PATH_T * dur, t]                                                # answers, then every frame
    te = np.r_[t, dur]
    D = np.r_[0, np.cumsum((np.r_[u[1:], u[-1]] + u) / 2 * np.diff(te))]               # distance since frame 0
    a = 1 + LAM * (np.clip(slope(D[:-1], p), .8, 1.25) - 1)
    r, w = p - a * D[:-1], np.exp(-.5 * ((tq[:, None] - t[None]) / TAU) ** 2)
    r0 = np.median(r)
    s = r0 + (w * np.clip(r - r0, -CLIP, CLIP)).sum(1) / w.sum(1) + a * np.interp(tq, te, D)
    rows[c] = [g.track.iloc[0], *row(m, s[:8]), g.conf.iloc[0]]
    fracs.append(g[['clip_id', 'k', 'track', 'conf']].assign(frac=np.clip(s[8:] / m['L'], 0, 1)))
pred = pd.DataFrame.from_dict(rows, orient='index', columns=['track', 'fraction_start', 'fraction_end'] + PCOLS + ['conf']).rename_axis('clip_id')
pred.to_csv(sys.argv[2])
if len(sys.argv) > 3:                                      # the place of every frame: pseudo labels for loc_head.py PSEUDO=
    pd.concat(fracs).to_csv(sys.argv[3], index=False)
print('clips', len(pred), 'head speed x', round(fr.sr.sum() / fr.v.sum(), 4))
if pred.index.isin(truth.index).all():
    report(score(pred, truth.loc[pred.index], maps), 'second decode')
