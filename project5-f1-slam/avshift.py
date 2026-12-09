"""C: move seen-track rows along the map by the car+track time offset measured by from_claude/avlag.py (picture vs sound).
A row of car c on track k moves by -GAIN * off_s(c, k) seconds: every answer point (start, end, six path points) is
moved along the map by that time at the track's usual speed there (median speed per 2 m of lap, train telemetry).
Run: python avshift.py in.csv offsets.csv car.csv out.csv   (offsets.csv: car, track, off_s; scores when the truth exists;
SPLIT=data/ev/hc_split.csv: speed curve from that split's train fold only)"""
import os, sys
import numpy as np, pandas as pd
from score import load_maps, load_truth, score, report, PCOLS

GAIN = float(os.environ.get('GAIN', .8))
maps, (truth, tel) = load_maps(), load_truth()
split = pd.read_csv(os.environ.get('SPLIT', 'data/split.csv'), index_col=0)
tel = tel[tel.clip_id.map(split.fold) == 'train'] if not os.environ.get('FINAL') else tel
ref = {}
for k, g in tel.groupby(tel.clip_id.map(truth.track)):
    n = int(maps[k]['L'] // 2) + 1
    ref[k] = g.speed_mps.groupby((g.track_fraction * maps[k]['L'] // 2).astype(int)).median().reindex(range(n)).interpolate(limit_direction='both').to_numpy()
p, car = pd.read_csv(sys.argv[1], index_col=0), pd.read_csv(sys.argv[3]).set_index('clip_id').car
off = pd.read_csv(sys.argv[2]).set_index(['car', 'track']).off_s
dt = pd.Series(off.reindex(pd.MultiIndex.from_arrays([car.reindex(p.index).to_numpy(), p.track.to_numpy()])).fillna(0).to_numpy(), p.index) * -GAIN
out = p.copy()
for c in p.index[(dt.abs() > 1e-3) & p.track.isin(list(ref))]:
    m, r = maps[p.track[c]], ref[p.track[c]]
    F = np.linspace(0, 1, len(m['s']))
    s0, s1 = np.interp(p.loc[c, ['fraction_start', 'fraction_end']].to_numpy(float), F, m['s'])
    sd = np.arange(max(0, s0 - 30), min(m['L'], s1 + 30), .5)                               # the six points lie on the map: find where
    xy = np.stack([np.interp(sd, m['s'], m['xy'][:, 0]), np.interp(sd, m['s'], m['xy'][:, 1])], 1)
    sp = sd[((p.loc[c, PCOLS].to_numpy(float).reshape(6, 1, 2) - xy[None]) ** 2).sum(2).argmin(1)]
    s = np.r_[s0, s1, sp]
    s = np.clip(s + dt[c] * r[np.minimum((s // 2).astype(int), len(r) - 1)], 0, m['L'])
    out.loc[c, ['fraction_start', 'fraction_end']] = np.interp(s[:2], m['s'], F)
    out.loc[c, PCOLS] = np.stack([np.interp(s[2:], m['s'], m['xy'][:, 0]), np.interp(s[2:], m['s'], m['xy'][:, 1])], 1).ravel()
out.to_csv(sys.argv[4])
print('rows', len(p), 'moved', int((out.fraction_start != p.fraction_start).sum()), 'time shift s 5/50/95%', dt[dt != 0].quantile([.05, .5, .95]).round(3).tolist())
if p.index.isin(truth.index).all():
    report(score(p, truth.loc[p.index], maps), 'before'), report(score(out, truth.loc[p.index], maps), f'after (GAIN {GAIN})')
