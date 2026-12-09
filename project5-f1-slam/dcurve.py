"""D: is 'label position - speed-integrated position' a fixed curve of the lap? Train-fold telemetry only: per track and
10 m of lap, the median of d(label metres) / d(speed metres) -> gain g(s). val_seen clips, TRUE start and TRUE speed:
positions by plain integration, and by integration with the gain. Prints span / path of both.  Run: python dcurve.py"""
import numpy as np, pandas as pd
from score import load_maps, load_truth, score, PATH_T, PCOLS

maps, (truth, tel), sp = load_maps(), load_truth(), pd.read_csv('data/split.csv', index_col=0)
import os; BIN = int(os.environ.get("BIN", 10))
tel = tel.assign(track=tel.clip_id.map(truth.track), fold=tel.clip_id.map(sp.fold))
gain = {}
for k, g in tel[tel.fold == 'train'].groupby('track'):
    L = maps[k]['L']
    dl = g.groupby('clip_id').track_fraction.diff() * L
    dl = (dl + L / 2) % L - L / 2                                   # across the start line
    dv = g.speed_mps * .02
    ok = dl.notna() & (dv > .2)
    b = (g.track_fraction[ok] * L // BIN).astype(int)
    gain[k] = (dl[ok].groupby(b).sum() / dv[ok].groupby(b).sum()).reindex(range(int(L // BIN) + 1)).interpolate(limit_direction='both').to_numpy()
print('gain quantiles 5/50/95% over all tracks', np.quantile(np.concatenate(list(gain.values())), [.05, .5, .95]).round(4))

def row(m, s):
    F = np.linspace(0, 1, len(m['s']))
    f = np.clip(np.interp(s, m['s'], F), 0, 1)
    return [f[0], max(f[1], f[0]), *np.stack([np.interp(f[2:], F, m['xy'][:, 0]), np.interp(f[2:], F, m['xy'][:, 1])], 1).ravel()]

out = {n: {} for n in ('plain', 'gain')}
for c, g in tel[tel.fold == 'val_seen'].groupby('clip_id', sort=False):
    k, m = truth.track[c], maps[truth.track[c]]; L, G = m['L'], gain[truth.track[c]]
    t, v, s0 = g.t_s.to_numpy(), g.speed_mps.to_numpy(), truth.fraction_start[c] * m['L']
    dt = np.diff(t, prepend=t[0]); tq = np.r_[0, t[-1], PATH_T * t[-1]]
    plain = s0 + np.cumsum(v * dt)
    s = np.empty(len(t)); x = s0
    for i in range(len(t)):
        x += v[i] * dt[i] * G[int(x % L // BIN)]; s[i] = x
    for n, a in (('plain', plain), ('gain', s)):
        out[n][c] = [k, *row(m, np.interp(tq, t, a))]
for n, d in out.items():
    p = pd.DataFrame.from_dict(d, orient='index', columns=['track', 'fraction_start', 'fraction_end'] + PCOLS)
    r = score(p, truth.loc[p.index], maps)
    print(f"{n:6s} val_seen true start + true speed n={len(r)}: start {r.s_start.mean():.4f} span {r.s_span.mean():.4f} path {r.s_path.mean():.4f} score {r.score.mean():.4f}")
