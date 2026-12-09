"""Car-held-out fold: can the speed trace place a clip without looking at the picture? Reference = median speed per 2 m
of lap from the train-fold telemetry; a held clip's sound speed is slid +-40 m around the head's start and the best
fit is taken. Prints the start score before / after (per clip, per car+track median, with true speed as the ceiling).
Run in hc/ after holdb.sh: ASPEED=.../aspeed.pkl python spdfix.py"""
import os
import numpy as np, pandas as pd
from score import load_maps, load_truth

maps, (truth, tel), sp = load_maps(), load_truth(), pd.read_csv('data/split.csv', index_col=0)
A, p, car = pd.read_pickle(os.environ['ASPEED']), pd.read_csv('rd0_val.csv', index_col=0), pd.read_csv('car.csv').set_index('clip_id').car
tr = tel[tel.clip_id.map(sp.fold) == 'train']
ref = {}
for k, g in tr.groupby(tr.clip_id.map(truth.track)):
    n = int(maps[k]['L'] // 2) + 1
    ref[k] = g.speed_mps.groupby((g.track_fraction * maps[k]['L'] // 2).astype(int)).median().reindex(range(n)).interpolate(limit_direction='both').to_numpy()
SH = np.arange(-40, 41)
def shift(v, s0, r):
    D = np.cumsum(v) / 50
    c = [np.abs(v - r[((s0 + d + D) // 2).astype(int) % len(r)])[::5].mean() for d in SH]
    return SH[int(np.argmin(c))], np.sort(c)[len(c) // 2] - min(c)
base = {}                                              # the matcher's own offset per track: train-fold clips slid around their TRUE start
for k, ids in truth.track[sp.index[sp.fold == 'train']].groupby(truth.track).groups.items():
    ids = list(ids[:300])
    base[k] = np.median([shift(np.asarray(A[c], float), truth.fraction_start[c] * maps[k]['L'], ref[k])[0] for c in ids])
print('matcher offset per track', {k[5:]: v for k, v in base.items()})
rows = []
for c, g in tel[tel.clip_id.isin(p.index)].groupby('clip_id', sort=False):
    k = truth.track[c]; L = maps[k]['L']; s0 = p.fraction_start[c] * L
    rows.append((c, k, car[c], s0 - truth.fraction_start[c] * L, *shift(np.asarray(A[c], float), s0, ref[k]), *shift(g.speed_mps.to_numpy(), s0, ref[k])))
d = pd.DataFrame(rows, columns=['clip', 'track', 'car', 'err', 'ds', 'sharp', 'dt', 'sharp_t']).set_index('clip')
S = lambda e: np.clip(1 - e.abs() / 100, 0, 1).mean().round(4)
gm = lambda x: d.groupby(['car', 'track'])[x].transform('median')
print('clips', len(d), 'corr(err, -sound shift)', np.corrcoef(d.err, -d.ds)[0, 1].round(3), 'corr with true speed', np.corrcoef(d.err, -d.dt)[0, 1].round(3))
for n, e in [('head', d.err), ('+ sound shift per clip', d.err + d.ds), ('+ half sound shift', d.err + d.ds / 2), ('+ sound shift, car+track median', d.err + gm('ds')),
             ('+ true-speed shift per clip', d.err + d.dt), ('+ true-speed shift, car+track median', d.err + gm('dt')), ('oracle: true car+track bias removed', d.err - gm('err'))]:
    print(f'{n:40s} s_start {S(e)}  median |e| {e.abs().median():.2f} m  mean e {e.mean():.2f}')
print(d.groupby('car')[['err', 'ds', 'dt']].median().round(2).to_string())
d['b'] = d.track.map(base); n = d.groupby(['car', 'track']).ds.transform('size')
for name, e in [('sound, car+track median, calibrated', d.err + gm('ds') - d.b), ('same, groups of 20+ clips only', d.err + (gm('ds') - d.b) * (n >= 20)),
                ('same, shrunk n/(n+10)', d.err + (gm('ds') - d.b) * n / (n + 10)), ('sound, car median over tracks, calibrated', d.err + (d.ds - d.b).groupby(d.car).transform('median'))]:
    print(f'{name:40s} s_start {S(e)}  median |e| {e.abs().median():.2f} m  mean e {e.mean():.2f}')
d.to_csv('spdfix.csv')
