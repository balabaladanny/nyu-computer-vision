"""Time shift of answer rows: removing a time offset of DT seconds from a row moves its start, end and six path points
each BACK along the map by v * DT (DT > 0 = the answer was DT seconds ahead; checked on held car 6: +0.17 s .9072 -> .9233), v = the clip's own speed at that moment (start 0, end T, path points at 25..75% of T).
Speed: frames csv (clip_id, k, snd, dur; 5 frames/s, sound speed) when SPEED is set, else the train telemetry (truth,
only for checks on train clips).  Rows: every row whose (car, track) is listed in the rows csv (clip_id).
Run: [SPEED=frames.csv.gz] python tshift.py in.csv rows.csv DT out.csv   (prints the score when the truth exists)"""
import os, sys
import numpy as np, pandas as pd
from score import load_maps, load_truth, score, report, PCOLS, PATH_T

maps, DT = load_maps(), float(sys.argv[3])
p, ids = pd.read_csv(sys.argv[1], index_col=0), pd.read_csv(sys.argv[2]).clip_id
if os.environ.get('SPEED'):
    f = pd.read_csv(os.environ['SPEED'], usecols=['clip_id', 'k', 'snd', 'dur'])
    spd = {c: (g.k.to_numpy() / 5, g.snd.to_numpy(), g.dur.iat[0]) for c, g in f[f.clip_id.isin(ids)].groupby('clip_id', sort=False)}
else:
    truth, tel = load_truth()
    spd = {c: (g.t_s.to_numpy(), g.speed_mps.to_numpy(), g.t_s.iat[-1]) for c, g in tel[tel.clip_id.isin(ids)].groupby('clip_id', sort=False)}
out, n = p.copy(), 0
for c in ids[ids.isin(p.index) & ids.isin(list(spd)) & ids.map(p.track).isin(list(maps))]:
    m, (t, v, T) = maps[p.track[c]], spd[c]
    F = np.linspace(0, 1, len(m['s']))
    s0, s1 = np.interp(p.loc[c, ['fraction_start', 'fraction_end']].to_numpy(float), F, m['s'])
    sd = np.arange(max(0, s0 - 30), min(m['L'], s1 + 30), .5)                               # the six points lie on the map: find where
    xy = np.stack([np.interp(sd, m['s'], m['xy'][:, 0]), np.interp(sd, m['s'], m['xy'][:, 1])], 1)
    sp = sd[((p.loc[c, PCOLS].to_numpy(float).reshape(6, 1, 2) - xy[None]) ** 2).sum(2).argmin(1)]
    s = np.clip(np.r_[s0, s1, sp] - DT * np.interp(np.r_[0, T, PATH_T * T], t, v), 0, m['L'])
    out.loc[c, ['fraction_start', 'fraction_end']] = np.interp(s[:2], m['s'], F)
    out.loc[c, PCOLS] = np.stack([np.interp(s[2:], m['s'], m['xy'][:, 0]), np.interp(s[2:], m['s'], m['xy'][:, 1])], 1).ravel()
    n += 1
out.to_csv(sys.argv[4])
d = (out.fraction_start - p.fraction_start)[out.fraction_start != p.fraction_start] * p.track.map(lambda k: maps[k]['L'] if k in maps else np.nan)
print(f'DT {DT:+.2f} s: rows {len(p)}, moved {n}, start moved m 5/50/95% {d.quantile([.05, .5, .95]).round(1).tolist()}')
if not os.environ.get('SPEED') and ids.isin(p.index).all():
    report(score(p, truth.loc[ids], maps), 'before'), report(score(out, truth.loc[ids], maps), f'after {DT:+.2f} s')
