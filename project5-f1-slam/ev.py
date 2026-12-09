"""The one evaluation. S = car-held-out val_seen (data/ev/hc_split.csv, fold val_seen: clips of three car clusters the
head never trained on), U = val_unseen (three held-out tracks, frozen features). Prints track/start/span/path and the
track-mean score of each, the blend 20/23 S + 3/23 U, and appends a row to results.csv.
Run: python ev.py seen.csv|- unseen.csv|- "hypothesis" "what changed" [decision]"""
import sys, os, time
import pandas as pd
from score import load_maps, load_truth, score

maps, truth = load_maps(), load_truth()[0]
folds = dict(S=pd.read_csv('data/ev/hc_split.csv', index_col=0).fold.eq('val_seen'), U=pd.read_csv('data/split.csv', index_col=0).fold.eq('val_unseen'))
row = dict(time=time.strftime('%m-%d %H:%M', time.gmtime()), hypothesis=sys.argv[3], change=sys.argv[4])
for k, f in zip('SU', sys.argv[1:3]):
    if f == '-':
        continue
    ids = folds[k].index[folds[k]]
    p = pd.read_csv(f, index_col=0); p = p[p.index.isin(ids)]
    r = score(p, truth.loc[p.index], maps)
    row.update({f'{k}_n': len(r), f'{k}_track': r.track.mean(), f'{k}_start': r.s_start.mean(), f'{k}_span': r.s_span.mean(), f'{k}_path': r.s_path.mean(),
                f'{k}': r.groupby('true_track').score.mean().mean()})
    print(f"{k} measured n={len(r)} of {len(ids)}: track {r.track.mean():.4f} start {r.s_start.mean():.4f} span {r.s_span.mean():.4f} path {r.s_path.mean():.4f} | track-mean score {row[k]:.4f}")
old = pd.read_csv('results.csv') if os.path.exists('results.csv') else pd.DataFrame()
base = old[old.change == 'baseline'].iloc[-1] if len(old) and (old.change == 'baseline').any() else row
S, U = row.get('S', base.get('S')), row.get('U', base.get('U'))
row.update(blend=20 / 23 * S + 3 / 23 * U, d_blend=20 / 23 * S + 3 / 23 * U - base.get('blend', 20 / 23 * S + 3 / 23 * U), LB='', decision=sys.argv[5] if len(sys.argv) > 5 else '')
print(f"blend 20/23 S + 3/23 U = {row['blend']:.4f} (vs baseline {row['d_blend']:+.4f})")
pd.concat([old, pd.DataFrame([row])]).round(4).to_csv('results.csv', index=False)
