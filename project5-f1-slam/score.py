"""Local scorer (official formula) + map / label loading. Everything else imports from here."""
import glob, unicodedata
import numpy as np, pandas as pd

DATA = 'data'
PATH_T = np.array([.25, .35, .45, .55, .65, .75])
PCOLS = [f'{a}{i}' for i in range(1, 7) for a in 'xy']


def load_maps():
    """track -> dict(s=cumulative metres [1001], xy=[1001,2], L=lap length). Saudi Arabia is not in the data."""
    maps = {}
    for f in glob.glob(f'{DATA}/tracks/*.csv'):
        m = pd.read_csv(f)
        xy = m[['x_m', 'y_m']].to_numpy()
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
        maps[unicodedata.normalize('NFC', m.track[0])] = dict(s=s, xy=xy, L=s[-1])
    maps.pop('2025_saudi_arabian')
    return dict(sorted(maps.items()))


def six_points(t, xy):
    """Path points at 25..75% of the clip duration. t [n], xy [n,2]."""
    tq = PATH_T * t[-1]
    return np.stack([np.interp(tq, t, xy[:, 0]), np.interp(tq, t, xy[:, 1])], 1)


def load_truth():
    """train.csv plus the six true path points (x1,y1..x6,y6) taken from the telemetry."""
    tr = pd.read_csv(f'{DATA}/train.csv').set_index('clip_id')
    tel = pd.read_pickle(f'{DATA}/tel.pkl')
    pts = {c: six_points(g.t_s.to_numpy(), g[['x_m', 'y_m']].to_numpy()).ravel()
           for c, g in tel.groupby('clip_id', sort=False)}
    return tr.join(pd.DataFrame.from_dict(pts, orient='index', columns=PCOLS)), tel


def path_error(P, Q):
    """RMSE after the best rotation+scale+translation of P onto Q, divided by the true path length."""
    if not np.isfinite(P).all():
        return np.inf
    p, q = P - P.mean(0), Q - Q.mean(0)
    a = (p * q).sum()                                   # 2-D similarity fit in closed form
    b = (p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]).sum()
    n = (p ** 2).sum() + 1e-12
    fit = np.stack([a * p[:, 0] - b * p[:, 1], b * p[:, 0] + a * p[:, 1]], 1) / n
    rmse = np.sqrt(((fit - q) ** 2).sum(1).mean())
    return rmse / max(np.hypot(*np.diff(Q, axis=0).T).sum(), 5.0)


def score(pred, truth, maps):
    """pred, truth: DataFrames indexed by clip_id with track, fraction_start, fraction_end, x1..y6.
    Returns a per-clip DataFrame: track, s_start, s_span, s_path, score (components are 0 when the track is wrong)."""
    p, t = pred.loc[truth.index], truth
    L = t.track.map(lambda k: maps[k]['L']).to_numpy()
    ok = (p.track.to_numpy() == t.track.to_numpy()).astype(float)
    e_start = L * np.abs(p.fraction_start - t.fraction_start)
    e_span = L * np.abs((p.fraction_end - p.fraction_start) - (t.fraction_end - t.fraction_start))
    P, Q = p[PCOLS].to_numpy().reshape(-1, 6, 2), t[PCOLS].to_numpy().reshape(-1, 6, 2)
    e_path = np.array([path_error(a, b) for a, b in zip(P, Q)])
    out = pd.DataFrame(dict(true_track=t.track, track=ok,
                            s_start=ok * np.clip(1 - e_start / 100, 0, 1),
                            s_span=ok * np.clip(1 - e_span / 60, 0, 1),
                            s_path=ok * np.clip(1 - e_path / .20, 0, 1),
                            e_start=e_start, e_span=e_span, e_path=e_path), index=t.index)
    out['score'] = out.track * .10 + .25 * out.s_start + .15 * out.s_span + .50 * out.s_path
    return out


def report(res, name=''):
    """Print clip-mean and per-track-mean of the score and its four parts."""
    cols = ['score', 'track', 's_start', 's_span', 's_path']
    print(f'{name:28s} n={len(res):5d}  clip-mean ' + '  '.join(f'{c}={res[c].mean():.4f}' for c in cols)
          + f'  | track-mean score={res.groupby("true_track").score.mean().mean():.4f}')
