"""Stage 2: training targets and the train/validation split. No video needed.
The true path is the reference map's racing line sampled at track_fraction(t), so the target path of a clip is the
map segment between its start and end fraction (smooth spline), walked with the timing of the speed column
(rescaled so the total equals the map distance). Per 25 fps step: distance moved ds and heading change dth.
Writes data/labels.npz (ds, dth, start, n per clip) and data/split.csv (clip_id, track, group, fold)."""
import numpy as np, pandas as pd
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

SEED, STEP = 4699, 2                                  # STEP 2 = every other 50 Hz row = the 25 fps video frames
HELD_OUT = ['2025_hungarian', '2025_australian', '2025_austrian']   # whole tracks never trained on (like the 3 test-only ones)
VAL_FRAC = 0.15                                       # share of laps per remaining track kept for validation


def target_path(m, f0, f1, speed):
    """Map segment f0..f1 sampled at the 25 fps frame times. m = one entry of load_maps(), speed = 50 Hz column."""
    line = CubicSpline(m['s'], m['xy'], bc_type='periodic')
    s0, s1 = np.interp([f0, f1], np.linspace(0, 1, len(m['s'])), m['s'])
    w = np.r_[0, np.cumsum((speed[1:] + speed[:-1]) / 2)]
    return line(s0 + (s1 - s0) * w[::STEP] / w[-1])


def motion_targets(xy):
    """Path [n,2] -> per-step distance ds [n-1] (m) and heading change dth [n-1] (rad); dth[0] = 0."""
    d = np.diff(xy, axis=0)
    ds = np.hypot(d[:, 0], d[:, 1])
    ang = np.unwrap(np.where(ds > 0.05, np.arctan2(d[:, 1], d[:, 0]), np.nan))
    ang = pd.Series(ang).ffill().bfill().fillna(0).to_numpy()        # standing still: keep the last heading
    return ds, np.r_[0, np.diff(ang)]


def integrate(ds, dth):
    """Inverse of motion_targets, up to a rotation and translation: steps -> path [n,2]."""
    ang = np.cumsum(dth)
    return np.r_[[[0, 0]], np.cumsum(np.stack([ds * np.cos(ang), ds * np.sin(ang)], 1), 0)]


def lap_groups(tel, track):
    """Clips cut from the same lap have the same speed at the same track position (< 0.05 m/s apart; other laps
    differ by > 0.1 somewhere). Compare speed-vs-fraction on a common grid and connect the matching clips."""
    grid, sig = np.linspace(0, 1, 501), {}
    for cid, g in tel.groupby('clip_id', sort=False):
        sig[cid] = np.interp(grid, g.track_fraction.to_numpy(), g.speed_mps.to_numpy(), left=np.nan, right=np.nan)
    ids = list(sig)
    pos, rows, cols = {c: i for i, c in enumerate(ids)}, [], []
    for _, members in track.groupby(track).groups.items():
        S = np.stack([sig[c] for c in members])
        for i, c in enumerate(members):
            d = np.abs(S - S[i])
            same = ((~np.isnan(d)).sum(1) >= 5) & (np.nan_to_num(d).max(1) < 0.05)
            rows += [pos[c]] * same.sum(); cols += [pos[m] for m in members[same]]
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(ids), len(ids)))
    return pd.Series(connected_components(g, directed=False)[1], index=ids)


def make_split(train, group):
    """fold = val_unseen for the held-out tracks, val_seen for VAL_FRAC of the laps of every other track, else train."""
    df = train[['track']].assign(group=group, fold='train')
    df.loc[df.track.isin(HELD_OUT), 'fold'] = 'val_unseen'
    rng = np.random.default_rng(SEED)
    for _, d in df[df.fold == 'train'].groupby('track'):
        laps = d.group.unique()
        df.loc[d.index[d.group.isin(rng.choice(laps, max(1, round(VAL_FRAC * len(laps))), replace=False))], 'fold'] = 'val_seen'
    return df


if __name__ == '__main__':
    from score import load_maps, load_truth, score, report, six_points, PCOLS
    truth, tel = load_truth()
    maps = load_maps()
    ds, dth, n, rows = [], [], [], {}
    for cid, g in tel.groupby('clip_id', sort=False):
        r = truth.loc[cid]
        a, b = motion_targets(target_path(maps[r.track], r.fraction_start, r.fraction_end, g.speed_mps.to_numpy()))
        ds.append(a), dth.append(b), n.append(len(a))
        rows[cid] = six_points(g.t_s.to_numpy()[::STEP][:len(a) + 1], integrate(a, b)).ravel()   # for the round-trip check
    np.savez('data/labels.npz', clip_id=np.array(list(rows)), n=np.array(n), start=np.r_[0, np.cumsum(n)[:-1]],
             ds=np.concatenate(ds).astype('f4'), dth=np.concatenate(dth).astype('f4'))

    split = make_split(truth, lap_groups(tel, truth.track))
    split.to_csv('data/split.csv')
    print(split.groupby('fold').agg(clips=('track', 'size'), tracks=('track', 'nunique'), laps=('group', 'nunique')))
    print('clips per lap:', split.groupby('group').size().describe()[['mean', '50%', 'max']].round(1).to_dict(),
          '| laps spanning >1 track:', (split.groupby('group').track.nunique() > 1).sum())

    # Round trip: perfect targets -> integrate -> official path score. Not 1.0: the official points carry timing jitter.
    pred = truth[['track', 'fraction_start', 'fraction_end']].join(pd.DataFrame.from_dict(rows, orient='index', columns=PCOLS))
    report(score(pred, truth, maps), 'targets integrated back')
    print('ds per step (m): mean %.2f std %.2f | dth per step (rad): std %.4f, 99.9%% |dth| %.3f'
          % (np.concatenate(ds).mean(), np.concatenate(ds).std(), np.concatenate(dth).std(),
             np.quantile(np.abs(np.concatenate(dth)), .999)))
