"""Time offset of the position answer from geometry alone (no labels): the map heading along the answered positions has
to turn when the odometry yaw turns. Per clip: the shift d (seconds; positions moved by speed x d) of the per-frame
answer that fits the yaw best. d above the reference of a track = the answer is behind by that much.
python lagfit.py odo_dir frames_test.csv.gz frames_held.csv out.csv   (frames: clip_id, k (5/s), pos (m), snd (m/s))"""
import glob, sys
import numpy as np, pandas as pd
from score import load_maps

R = '/scratch/cl8806/p5'
maps, grid = load_maps(), np.arange(-1.5, 1.501, .02)
odo = {}; [odo.update(pd.read_pickle(f)) for f in glob.glob(sys.argv[1] + '/odo_*.pkl')]
car = {'test': pd.read_csv(f'{R}/pred/car_all.csv', index_col=0).car, 'held': pd.read_csv(f'{R}/pred/hc_car.csv', index_col=0).car}
MH = {}
for k, m in maps.items():
    d = np.diff(m['xy'], axis=0); MH[k] = ((m['s'][:-1] + m['s'][1:]) / 2, np.unwrap(np.arctan2(d[:, 1], d[:, 0])))


def lag(track, t, pos, v, yaw):
    L, (sm, hm) = maps[track]['L'], MH[track]
    s = np.unwrap(pos * 2 * np.pi / L) * L / (2 * np.pi)
    to = (np.arange(len(yaw)) + 1) * .08; ok = to <= t[-1] + .1; to, psi = to[ok], np.cumsum(yaw)[ok]
    so, vo = np.interp(to, t, s), np.interp(to, t, v)
    Hd = lambda x: np.interp(x % L, sm, hm) + np.floor(x / L) * (hm[-1] - hm[0])
    e = np.array([np.var(Hd(so + vo * d) - psi) for d in grid])
    return grid[e.argmin()], e.min(), np.ptp(Hd(so))


rows = []
for name, f in (('test', sys.argv[2]), ('held', sys.argv[3])):
    fr = pd.read_csv(f); print(name, f, list(fr.columns), fr.clip_id.nunique(), flush=True)
    for c, g in fr.groupby('clip_id', sort=False):
        tr = g.track.mode()[0]
        if c not in odo or tr not in maps or len(g) < 5: continue
        g = g[g.track == tr]
        rows.append((c, name, tr, car[name].get(c, -1), g.conf.mean(), *lag(tr, g.k.to_numpy() / 5, g.pos.to_numpy(), g.snd.to_numpy(), odo[c][:, 1])))
r = pd.DataFrame(rows, columns=['clip_id', 'set', 'track', 'car', 'conf', 'd', 'e', 'turn']).set_index('clip_id')
r.to_csv(sys.argv[4]); print(r.groupby('set').d.describe().round(3))
q = r[(r.turn > .5) & (r.d.abs() < 1.45) & (r.conf > .9)]
se = lambda x: 1.4826 * (x - x.median()).abs().median() / np.sqrt(len(x))
t = q[q.set == 'test']; ref = t[t.car != 0].groupby('track').d.median()
print('TEST per track: ref = median d of the cars other than cluster 0; ahead = ref - d (seconds, + = answer ahead)')
for tr, g in t.groupby('track'):
    print(tr, 'ref %.3f' % ref.get(tr, np.nan), ' | '.join(f'car{k} n={len(x)} ahead {ref.get(tr, np.nan) - x.d.median():+.3f} se {se(x.d):.3f}' for k, x in g.groupby('car') if len(x) >= 15))
m = t[t.car == 0]; print('McLaren all tracks: n', len(m), 'ahead mean of per-clip (ref - d): %.3f median %.3f' % ((m.track.map(ref) - m.d).mean(), (m.track.map(ref) - m.d).median()))
h = q[q.set == 'held'].copy(); tr_ = pd.read_csv(f'{R}/odo/data/train.csv', index_col=0)
fr = pd.read_csv(sys.argv[3]).groupby('clip_id').first(); L = h.track.map(lambda k: maps[k]['L'])
h['err'] = ((fr.pos[h.index] / L - tr_.fraction_start[h.index] + .5) % 1 - .5) * L / fr.snd[h.index].clip(lower=10)
h = h[h.err.abs() < 1.5]
print('HELD cars (truth known): per car median d, true offset (s, + = ahead)')
print(h.groupby('car').agg(n=('d', 'size'), d=('d', 'median'), true=('err', 'median')).round(3))
g = h.groupby(['car', 'track']).agg(n=('d', 'size'), d=('d', 'median'), true=('err', 'median')); g = g[g.n >= 15]
g['dref'] = g.d - g.index.get_level_values('track').map(h.groupby('track').d.median() + h.groupby('track').err.median())
print(g.round(3).to_string()); print('groups', len(g), 'corr(-dref, true)', np.corrcoef(-g.dref, g.true)[0, 1].round(3), 'corr(-d, true)', np.corrcoef(-g.d, g.true)[0, 1].round(3))
