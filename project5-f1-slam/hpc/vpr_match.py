"""Retrieval branch (held-car check) on per-frame features that already exist (feat.npy [frames, dim] + feat.csv: clip_id,
start, n; 5 frames/s): every frame of a held-car clip is matched to the train-fold frames of its track (centred cosine, top K); a database frame's track position comes from the telemetry. Clip start = circular median over its
frames of (retrieved position - distance driven so far). Compared and fused with the head's start (pred/hc_rd_all.csv).
python vpr_match.py feat_prefix out.csv   (c2base/feat_train = backbone fine-tuned without the held cars)"""
import glob, sys
import numpy as np, pandas as pd
from score import load_maps

R, K, FPS = '/scratch/cl8806/p5', 5, 5.0
maps = load_maps()
X = np.load(sys.argv[1] + '.npy', mmap_mode='r'); fc = pd.read_csv(sys.argv[1] + '.csv')
idx = pd.DataFrame(dict(clip_id=np.repeat(fc.clip_id.to_numpy(), fc.n), k=np.concatenate([np.arange(n) for n in fc.n]), i=np.concatenate([np.arange(a, a + n) for a, n in zip(fc.start, fc.n)])))
hc = pd.read_csv(f'{R}/pred/hc_split.csv', index_col=0); tel = pd.read_pickle(f'{R}/odo/data/tel.pkl'); tel = tel[tel.clip_id.isin(idx.clip_id.unique())]
tr = pd.read_csv(f'{R}/odo/data/train.csv', index_col=0); head = pd.read_csv(f'{R}/pred/hc_rd_all.csv', index_col=0); car = pd.read_csv(f'{R}/pred/hc_car.csv', index_col=0).car
idx = idx[idx.clip_id.map(hc.fold).isin(['train', 'val_seen'])].reset_index(drop=True)
idx['track'], idx['fold'], idx['pos'], idx['dist'] = idx.clip_id.map(hc.track), idx.clip_id.map(hc.fold), np.nan, np.nan
G = {c: g for c, g in tel.groupby('clip_id', sort=False)}
for c, g in idx.groupby('clip_id', sort=False):
    t, q = G[c], g.k.to_numpy() / FPS; ts, v = t.t_s.to_numpy(), t.speed_mps.to_numpy(); L = maps[hc.track[c]]['L'] if hc.track[c] in maps else np.nan
    cum = np.r_[0, np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(ts))]
    idx.loc[g.index, 'dist'] = np.interp(q, ts, cum)
    idx.loc[g.index, 'pos'] = (tr.fraction_start[c] * L + np.interp(q, ts, cum)) % L
print('frames', len(idx), idx.fold.value_counts().to_dict(), flush=True)
cmed = lambda a, L: (np.angle(np.exp(2j * np.pi * a / L).mean()) % (2 * np.pi)) * L / (2 * np.pi)          # circular mean, robustified below
rows, fe = [], []
for trk, g in idx.groupby('track'):
    if trk not in maps: continue
    L, d, q = maps[trk]['L'], g[g.fold == 'train'], g[g.fold == 'val_seen']
    if not len(q) or not len(d): continue
    D = X[d.i.to_numpy()].astype('f4'); mu = D.mean(0); nz = lambda a: (a - mu) / np.linalg.norm(a - mu, axis=1, keepdims=True)
    S = nz(X[q.i.to_numpy()].astype('f4')) @ nz(D).T; top = np.argsort(-S, 1)[:, :K]; P = d.pos.to_numpy()[top]                      # [nq, K] positions
    p1 = P[:, 0]; err1 = (p1 - q.pos.to_numpy() + L / 2) % L - L / 2; fe.append(err1)
    s0f = (P - q.dist.to_numpy()[:, None]) % L                                                                   # start implied by each match
    for c, j in q.groupby('clip_id', sort=False).indices.items():
        a = s0f[j].ravel(); ref = a[np.argmin([np.abs((a - b + L / 2) % L - L / 2).sum() for b in a])]         # medoid on the circle
        dev = (a - ref + L / 2) % L - L / 2; s_ret = ref + np.median(dev[np.abs(dev) < 60]) if (np.abs(dev) < 60).any() else ref
        tru, hd = tr.fraction_start[c] * L, head.fraction_start[c] * L
        w = lambda x: (x - tru + L / 2) % L - L / 2
        rows.append((c, trk, car.get(c, -1), len(j), w(hd), w(s_ret), np.abs(dev).mean()))
r = pd.DataFrame(rows, columns=['clip_id', 'track', 'car', 'n', 'e_head', 'e_ret', 'spread']).set_index('clip_id'); r.to_csv(sys.argv[2])
fe = np.abs(np.concatenate(fe)); print('frame top-1 error m: median %.1f, within 5/10/25 m: %.3f %.3f %.3f' % (np.median(fe), (fe < 5).mean(), (fe < 10).mean(), (fe < 25).mean()))
st = lambda e: 'median %.2f mean %.2f >30m %.3f' % (e.abs().median(), e.abs().clip(upper=200).mean(), (e.abs() > 30).mean())
print('clips', len(r)); print('head     ', st(r.e_head)); print('retrieval', st(r.e_ret)); print('corr of signed errors (both < 30 m)', r[(r.e_head.abs() < 30) & (r.e_ret.abs() < 30)][['e_head', 'e_ret']].corr().iloc[0, 1].round(3))
for wt in (.2, .3, .5):
    ok = (r.e_ret - r.e_head).abs() < 30; f = r.e_head + wt * (r.e_ret - r.e_head) * ok; print('fused w', wt, st(f))
print(r.groupby('car').apply(lambda g: pd.Series(dict(n=len(g), head=g.e_head.abs().median(), ret=g.e_ret.abs().median(), head_bias=g.e_head.median(), ret_bias=g.e_ret.median(),
                                                      fused3=(g.e_head + .3 * (g.e_ret - g.e_head) * ((g.e_ret - g.e_head).abs() < 30)).abs().median()))).round(2))
