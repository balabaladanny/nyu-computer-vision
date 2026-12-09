"""C1: clips cut from the same lap overlap in time (links from stitch.py: clip b starts lag_s into clip a), so their
places must agree: start_b = place of a at lag_s. Least squares over the starts of every linked group: each clip keeps
its own start with weight 1, each link pulls with weight LINK. Every row then moves along the map by its correction.
Run: python c1.py pred.csv frames_out.csv links.csv out.csv   (pred + frames_out from redecode.py; scores when labelled)"""
import os, sys
import numpy as np, pandas as pd
from scipy.sparse import coo_matrix, identity
from scipy.sparse.linalg import spsolve
from score import load_maps, load_truth, score, report, PCOLS

LINK, NCC, FPS, CAP = float(os.environ.get('LINK', 1)), .97, 5, float(os.environ.get('CAP', 30))
maps, truth = load_maps(), load_truth()[0]
p, fr, l = pd.read_csv(sys.argv[1], index_col=0), pd.read_csv(sys.argv[2]), pd.read_csv(sys.argv[3])
l = l[(l.ncc > NCC) & l.a.isin(p.index) & l.b.isin(p.index)]
l = l[(p.track[l.a].to_numpy() == p.track[l.b].to_numpy())]
L = p.track.map(lambda k: maps[k]['L'])
pos = {c: g.frac.to_numpy() * L[c] for c, g in fr.groupby('clip_id', sort=False)}
s0 = p.fraction_start * L
gap = np.array([np.interp(lag, np.arange(len(pos[a])) / FPS, pos[a]) - pos[a][0] for a, lag in zip(l.a, l.lag_s)])   # metres a moves before b starts
i, j = p.index.get_indexer(l.a), p.index.get_indexer(l.b)
res = s0.to_numpy()[j] - s0.to_numpy()[i] - gap                                            # how far the pair disagrees now
ok = np.abs(res) < CAP                                                                     # a lap wrap or a wrong link: leave it out
i, j, res = i[ok], j[ok], res[ok]
n, k = len(p), len(i)
A = coo_matrix((np.r_[-np.ones(k), np.ones(k)], (np.r_[np.arange(k), np.arange(k)], np.r_[i, j])), shape=(k, n)).tocsr()
d = spsolve((identity(n) + LINK * A.T @ A).tocsc(), -LINK * A.T @ res)                     # corrections to the starts, metres
print('links used', k, 'of', len(l), 'clips moved', int((np.abs(d) > .01).sum()), 'median |disagreement| %.2f m -> %.2f m' % (np.median(np.abs(res)), np.median(np.abs(res + d[j] - d[i]))))
out = p.copy()
for c, dc in zip(p.index, d):
    if abs(dc) < .01:
        continue
    m = maps[p.track[c]]; F = np.linspace(0, 1, len(m['s']))
    a, b = np.interp(p.loc[c, ['fraction_start', 'fraction_end']].to_numpy(float), F, m['s'])
    sd = np.arange(max(0, a - 30), min(m['L'], b + 30), .5)
    xy = np.stack([np.interp(sd, m['s'], m['xy'][:, 0]), np.interp(sd, m['s'], m['xy'][:, 1])], 1)
    sp = sd[((p.loc[c, PCOLS].to_numpy(float).reshape(6, 1, 2) - xy[None]) ** 2).sum(2).argmin(1)]
    s = np.clip(np.r_[a, b, sp] + dc, 0, m['L'])
    out.loc[c, ['fraction_start', 'fraction_end']] = np.interp(s[:2], m['s'], F)
    out.loc[c, PCOLS] = np.stack([np.interp(s[2:], m['s'], m['xy'][:, 0]), np.interp(s[2:], m['s'], m['xy'][:, 1])], 1).ravel()
out.to_csv(sys.argv[4])
if p.index.isin(truth.index).all():
    lk = p.index[np.unique(np.r_[i, j])]
    for name, q in (('before', p), ('after ', out)):
        report(score(q, truth.loc[q.index], maps), name + ' all'); report(score(q.loc[lk], truth.loc[lk], maps), name + ' linked clips')
