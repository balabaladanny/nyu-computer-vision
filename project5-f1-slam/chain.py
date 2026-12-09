"""New tracks: clips cut from one lap (links from stitch.py) are joined into one long drive before the map matching.
On a common 80 ms clock the drive has the sound distance and the video turning of its clips (averaged where they
overlap); it is matched once, on maps laid out three laps long so a drive may cross the start line, and every clip
reads its start, end and six points off it. A clip without links is a drive of its own.
Writes out.csv (the answers) and pseudo_out.csv (clip_id, k = 5 fps frame, track, frac: targets for loc_head.py PSEUDO=).
Run: python chain.py odo_pred.pkl aspeed.pkl links.csv out.csv track1 track2 track3   (scores when the truth exists;
NCC=2 uses no links)"""
import os, sys
from collections import defaultdict
import numpy as np, pandas as pd
from score import load_maps, load_truth, score, report, six_points, PCOLS
from labels import integrate
from locate import Matcher

SCALES, NCC = [.88, .92, .96, 1, 1.04, 1.08, 1.12], float(os.environ.get('NCC', .97))
maps, odo, A = load_maps(), pd.read_pickle(sys.argv[1]), pd.read_pickle(sys.argv[2])
cand = {k: maps[k] for k in sys.argv[5:]}
M = Matcher({k: dict(xy=np.r_[m['xy'], m['xy'][1:], m['xy'][1:]], s=np.r_[m['s'], m['s'][1:] + m['L'], m['s'][1:] + 2 * m['L']], L=3 * m['L'])
             for k, m in cand.items()})
steps = lambda c: np.pad(A[c], (0, 4 * len(odo[c])), 'edge')[:4 * len(odo[c])].reshape(-1, 4).sum(1) * 0.02     # sound metres per step


def answers(L):
    """Links -> answer per clip, number of clips in each clip's drive, lap position of every 5 fps frame."""
    near, at, out, size, frames = defaultdict(list), {}, {}, {}, []
    for a, b, lag in zip(L.a, L.b, L.lag_s):
        near[a].append((b, lag)), near[b].append((a, -lag))
    for root in odo:
        if root in at:
            continue
        at[root], drive, todo = 0, [root], [root]              # at = step of the drive's clock at which the clip starts
        while todo:
            a = todo.pop()
            for b, lag in near[a]:
                if b not in at:
                    at[b] = at[a] + round(lag / 0.08); drive.append(b); todo.append(b)
        k0 = min(at[c] for c in drive)
        n = max(at[c] - k0 + len(odo[c]) for c in drive)
        tot, cnt = np.zeros((n, 2)), np.zeros((n, 1))
        for c in drive:
            i = at[c] - k0
            tot[i:i + len(odo[c])] += np.stack([steps(c), odo[c][:, 1]], 1); cnt[i:i + len(odo[c])] += 1
        ds, dth = (tot / np.maximum(cnt, 1)).T
        xy = integrate(ds, dth)
        c, (track, f0, _, _) = min([(c, M.locate(xy * c)) for c in SCALES], key=lambda f: f[1][3].min())
        m = cand[track]
        s = (3 * f0 * m['L'] + (1 + c) / 2 * np.r_[0, np.cumsum(ds)])                    # metres along the 3-lap map
        for c in drive:
            i, j = at[c] - k0, at[c] - k0 + len(odo[c])
            s0 = s[i] % m['L']
            f = np.interp([s0, min(s0 + s[j] - s[i], m['L'])], m['s'], np.linspace(0, 1, len(m['s'])))
            out[c], size[c] = [track, *f, *six_points(np.arange(j - i + 1) * 0.08, xy[i:j + 1]).ravel()], len(drive)
            k = np.arange(int(np.ceil((j - i + 1) * 0.08 * 5)))
            frames.append(pd.DataFrame(dict(clip_id=c, k=k, track=track, frac=np.clip((s0 + np.interp(k / 5, np.arange(j - i + 1) * 0.08, s[i:j + 1] - s[i])) / m['L'], 0, 1))))
    return pd.DataFrame.from_dict(out, orient='index', columns=['track', 'fraction_start', 'fraction_end'] + PCOLS).rename_axis('clip_id'), pd.Series(size), pd.concat(frames)


L = pd.read_csv(sys.argv[3]).query(f'ncc > {NCC}')
L = L[L.a.isin(odo) & L.b.isin(odo)]
pred, size, frames = answers(L)
pred.to_csv(sys.argv[4]), frames.to_csv('pseudo_' + sys.argv[4], index=False)
print(f'{len(odo)} clips, {len(L)} links, drives of 1/2/3/4+ clips: {[(size == k).sum() for k in (1, 2, 3)] + [(size > 3).sum()]}', flush=True)
truth = load_truth()[0]
if pred.index.isin(truth.index).all():
    res, alone = score(pred, truth.loc[pred.index], maps), score(answers(L[:0])[0], truth.loc[pred.index], maps)
    report(alone, 'every clip alone'), report(res, 'joined drives')
    for name, k in [('alone in its drive', size == 1), ('2 clips', size == 2), ('3+ clips', size > 2)]:
        if k.any():
            report(alone[k[alone.index].to_numpy()], f'{name}: alone'), report(res[k[res.index].to_numpy()], f'{name}: joined')
