"""Position of a clip from its sound-linked neighbours (for rows that have a track but no chain position).
A neighbour's answer gives its metres along the map over time (start, end, odometry distance in between, stretched to the
answer's span). The link gives the clip's start on the neighbour's clock; where the clip runs outside the neighbour its own
sound speed carries on from the neighbour's edge. Several neighbours: median. Start, end and six points are read off the map.
Run: python nb.py base.csv odo.pkl links.csv frames.csv ids.csv out.csv   (ids = rows to place; scores when the truth exists)"""
import sys
import numpy as np, pandas as pd
import numpy.core as nc, numpy.core.numeric
for k in ('', '.multiarray', '.numeric'): sys.modules.setdefault('numpy._core' + k, sys.modules['numpy.core' + k])   # pickles written by numpy 2
from score import load_maps, load_truth, score, report, PCOLS, PATH_T

maps, p, odo, L = load_maps(), pd.read_csv(sys.argv[1], index_col=0), pd.read_pickle(sys.argv[2]), pd.read_csv(sys.argv[3])
f, ids = pd.read_csv(sys.argv[4], usecols=['clip_id', 'k', 'snd', 'dur']), pd.read_csv(sys.argv[5]).clip_id
spd = {c: (g.k.to_numpy() / 5, g.snd.to_numpy(), g.dur.iat[0]) for c, g in f[f.clip_id.isin(ids)].groupby('clip_id', sort=False)}
L = L[L.ncc > .97]
near = pd.concat([L.assign(c=L.a, n=L.b, t0=-L.lag_s), L.assign(c=L.b, n=L.a, t0=L.lag_s)])[['c', 'n', 't0']]   # t0 = clip start on the neighbour's clock
near = near[near.c.isin(list(spd)) & near.n.isin(list(odo)) & near.n.isin(p.index)]
out, done = p.copy(), []
for c, g in near.groupby('c'):
    t, v, T = spd[c]
    tq, own, S = np.r_[0, T, PATH_T * T], np.r_[0, np.cumsum(v) / 5], []                   # own metres from own start, at 0, .2, .4 ... s
    for n, t0 in zip(g.n, g.t0):
        if p.track[n] != p.track[c] or t0 > len(odo[n]) * .08 or t0 + T < 0:
            continue
        m = maps[p.track[n]]
        d = np.r_[0, np.cumsum(odo[n][:, 0])]; tn = np.arange(len(d)) * .08
        span = (p.fraction_end[n] - p.fraction_start[n]) * m['L']
        sn = p.fraction_start[n] * m['L'] + d * (span / d[-1] if p.fraction_end[n] < 1 - 1e-6 else 1)
        tau, D = tq + t0, lambda x: np.interp(x, np.arange(len(own)) / 5, own)
        S.append(np.where(tau < 0, sn[0] - (D(-t0) - D(tq)), np.where(tau > tn[-1], sn[-1] + D(tq) - D(tn[-1] - t0), np.interp(tau, tn, sn))))
    if S:
        m = maps[p.track[c]]; s = np.median(S, 0); F = np.linspace(0, 1, len(m['s']))
        a = s[0] % m['L']; s = s - s[0] + a
        out.loc[c, ['fraction_start', 'fraction_end']] = np.interp([a, min(s[1], m['L'])], m['s'], F)
        out.loc[c, PCOLS] = np.stack([np.interp(s[2:] % m['L'], m['s'], m['xy'][:, 0]), np.interp(s[2:] % m['L'], m['s'], m['xy'][:, 1])], 1).ravel()
        done.append(c)
out.to_csv(sys.argv[6])
print(f'asked {len(ids)}, with own sound {len(spd)}, placed {len(done)}')
truth = load_truth()[0]
if done and pd.Index(done).isin(truth.index).all():
    report(score(p, truth.loc[done], maps), 'own answer'), report(score(out, truth.loc[done], maps), 'from neighbours')
