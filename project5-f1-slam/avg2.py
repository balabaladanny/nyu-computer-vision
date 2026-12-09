"""Mean of two prediction files (two backbones, same pipeline): start, end and path points averaged where both name the
same track and the starts are within .2 lap; elsewhere the row of the more confident file (conf column, else the first).
Run: python avg2.py a.csv b.csv out.csv   (scores when the clips are in train.csv)"""
import sys
import numpy as np, pandas as pd
from score import load_maps, load_truth, score, report

a, b = pd.read_csv(sys.argv[1], index_col=0), pd.read_csv(sys.argv[2], index_col=0)
i = a.index.intersection(b.index)
num = [c for c in a.columns if c not in ('track', 'conf')]
ok = (a.track[i] == b.track[i]) & ((a.fraction_start[i] - b.fraction_start[i]).abs() < .2)
out = a.copy()
out.loc[i[ok], num] = (a.loc[i[ok], num] + b.loc[i[ok], num]) / 2
if 'conf' in a:
    sw = i[~ok & (b.conf[i] > a.conf[i])]
    out.loc[sw] = b.loc[sw]
out.to_csv(sys.argv[3])
print('rows', len(out), 'averaged', int(ok.sum()), 'of', len(i))
truth = load_truth()[0]
if out.index.isin(truth.index).all():
    for n, p in (('a', a), ('b', b), ('mean', out)):
        report(score(p.loc[i], truth.loc[i], load_maps()), n)
