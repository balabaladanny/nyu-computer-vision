"""Seen-track test rows: remove the start offset a car brings (measured in spdfix.py on a car-held-out fold: s_start
.914 -> .927). The clip's sound speed is slid +-40 m against the track's median speed-vs-position curve (train
telemetry); the median slide of a car cluster on a track, minus the matcher's own offset on that track, shrunk by
n/(n+10), moves every row of that group along the map.  Run: ASPEED=aspeed.pkl python spdapply.py in.csv car.csv out.csv"""
import os, sys
import numpy as np, pandas as pd
from score import load_maps, load_truth, PCOLS

maps, (truth, tel) = load_maps(), load_truth()
A, p, car = pd.read_pickle(os.environ['ASPEED']), pd.read_csv(sys.argv[1], index_col=0), pd.read_csv(sys.argv[2]).set_index('clip_id').car
ref = {}
for k, g in tel.groupby(tel.clip_id.map(truth.track)):
    n = int(maps[k]['L'] // 2) + 1
    ref[k] = g.speed_mps.groupby((g.track_fraction * maps[k]['L'] // 2).astype(int)).median().reindex(range(n)).interpolate(limit_direction='both').to_numpy()
SH = np.arange(-40, 41)
def shift(c, s0, k):
    v = np.asarray(A[c], float); D = np.cumsum(v) / 50
    return SH[int(np.argmin([np.abs(v - ref[k][((s0 + d + D) // 2).astype(int) % len(ref[k])])[::5].mean() for d in SH]))]
base = {k: np.median([shift(c, truth.fraction_start[c] * maps[k]['L'], k) for c in ids[:300]]) for k, ids in truth.groupby('track').groups.items()}
seen = p.index[p.track.isin(list(ref)) & (p.conf >= .8)]              # the low-confidence rows are new-track clips, answered elsewhere
ds = pd.Series({c: shift(c, p.fraction_start[c] * maps[p.track[c]]['L'], p.track[c]) for c in seen})
grp = [car.reindex(seen).to_numpy(), p.track[seen].to_numpy()]
n = ds.groupby(grp).transform('size')
delta = ((ds.groupby(grp).transform('median') - p.track[seen].map(base)) * n / (n + 10)).fillna(0)
print(pd.DataFrame(dict(car=grp[0], track=grp[1], d=delta)).groupby(['car', 'track']).d.agg(['first', 'size']).unstack(0).round(1).to_string())
print('rows moved', len(seen), 'of', len(p), 'delta quantiles 5/25/50/75/95%', delta.quantile([.05, .25, .5, .75, .95]).round(1).tolist())
out = p.copy()
for c in seen:
    m = maps[p.track[c]]; F = np.linspace(0, 1, len(m['s'])); d = delta[c]
    s0, s1 = np.interp(p.loc[c, ['fraction_start', 'fraction_end']].to_numpy(float), F, m['s'])
    sd = np.arange(max(0, s0 - 30), min(m['L'], s1 + 30), .5)                               # the six points lie on the map: find where
    xy = np.stack([np.interp(sd, m['s'], m['xy'][:, 0]), np.interp(sd, m['s'], m['xy'][:, 1])], 1)
    sp = sd[((p.loc[c, PCOLS].to_numpy(float).reshape(6, 1, 2) - xy[None]) ** 2).sum(2).argmin(1)]
    s = np.clip(np.r_[s0, s1, sp] + d, 0, m['L'])
    out.loc[c, ['fraction_start', 'fraction_end']] = np.interp(s[:2], m['s'], F)
    out.loc[c, PCOLS] = np.stack([np.interp(s[2:], m['s'], m['xy'][:, 0]), np.interp(s[2:], m['s'], m['xy'][:, 1])], 1).ravel()
out.to_csv(sys.argv[3])
