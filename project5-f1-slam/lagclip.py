"""Per-clip start correction from geometry (no labels). hpc/lagfit.py gives, per clip, the time shift d that makes the
map heading along the answered positions fit the odometry yaw; ahead = (median d of the clip's track) - d seconds.
Each answer row is moved back along the map by W x ahead x its own speed (start, end, six points; tshift.py maths).
python lagclip.py in.csv codes.txt held|test W out.csv   (codes: one char per sorted clip id, d = (index - 30) / 50, z = none)
env SPEED=frames.csv.gz (sound speed) for test; without it the train telemetry speed (checks, prints the score)"""
import os, sys
import numpy as np, pandas as pd
from score import load_maps, load_truth, score, report, PCOLS, PATH_T

A = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxy'
CAP, MINN = float(os.environ.get('CAP', .5)), 10
maps, W = load_maps(), float(sys.argv[4])
p = pd.read_csv(sys.argv[1], index_col=0)
ids = sorted(pd.read_csv('data/sample_submission.csv').clip_id) if sys.argv[3] == 'test' else \
    sorted(pd.read_csv('data/ev/hc_split.csv').query('fold == "val_seen"').clip_id)
codes = open(sys.argv[2]).read().strip(); assert len(codes) == len(ids)
d = pd.Series([np.nan if c == 'z' else (A.index(c) - 30) / 50 for c in codes], ids).dropna()
d = d[d.index.isin(p.index) & (d.abs() < .59)]
tr = p.track[d.index]; ref = d.groupby(tr).transform('median'); n = d.groupby(tr).transform('size')
dt = (W * (ref - d).clip(-CAP, CAP))[(n >= MINN) & tr.isin(list(maps)).to_numpy()]
if os.environ.get('SPEED'):
    f = pd.read_csv(os.environ['SPEED'], usecols=['clip_id', 'k', 'snd', 'dur'])
    spd = {c: (g.k.to_numpy() / 5, g.snd.to_numpy(), g.dur.iat[0]) for c, g in f[f.clip_id.isin(dt.index)].groupby('clip_id', sort=False)}
else:
    truth, tel = load_truth()
    spd = {c: (g.t_s.to_numpy(), g.speed_mps.to_numpy(), g.t_s.iat[-1]) for c, g in tel[tel.clip_id.isin(dt.index)].groupby('clip_id', sort=False)}
out = p.copy()
for c in dt.index[dt.index.isin(list(spd))]:
    m, (t, v, T) = maps[p.track[c]], spd[c]
    F = np.linspace(0, 1, len(m['s']))
    s0, s1 = np.interp(p.loc[c, ['fraction_start', 'fraction_end']].to_numpy(float), F, m['s'])
    sd = np.arange(max(0, s0 - 30), min(m['L'], s1 + 30), .5)
    xy = np.stack([np.interp(sd, m['s'], m['xy'][:, 0]), np.interp(sd, m['s'], m['xy'][:, 1])], 1)
    if s1 <= s0 or not len(sd): continue                                    # clip crosses the lap line: left as is
    sp = sd[((p.loc[c, PCOLS].to_numpy(float).reshape(6, 1, 2) - xy[None]) ** 2).sum(2).argmin(1)]
    s = np.clip(np.r_[s0, s1, sp] - dt[c] * np.interp(np.r_[0, T, PATH_T * T], t, v), 0, m['L'])
    out.loc[c, ['fraction_start', 'fraction_end']] = np.interp(s[:2], m['s'], F)
    out.loc[c, PCOLS] = np.stack([np.interp(s[2:], m['s'], m['xy'][:, 0]), np.interp(s[2:], m['s'], m['xy'][:, 1])], 1).ravel()
out.to_csv(sys.argv[5])
print(f'W {W}: rows {len(p)}, with a lag {len(dt)}, moved {int((out.fraction_start != p.fraction_start).sum())}, |dt| median {dt.abs().median():.3f} s')
if not os.environ.get('SPEED'):
    i = p.index[p.index.isin(truth.index)]
    report(score(p.loc[i], truth.loc[i], maps), 'before'), report(score(out.loc[i], truth.loc[i], maps), f'after W {W}')
