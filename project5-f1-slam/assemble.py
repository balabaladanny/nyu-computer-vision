"""Last step: the submission file. Head predictions for every test clip; the clips answered by the pseudo-label head
(new tracks) take that head's rows instead.  Run: python assemble.py pred_valmix.csv pseudo_pred.csv out.csv"""
import sys, unicodedata
import numpy as np, pandas as pd

head, new = pd.read_csv(sys.argv[1], index_col=0), pd.read_csv(sys.argv[2], index_col=0)
cols = list(pd.read_csv('data/sample_submission.csv', index_col=0).columns)
out = head[cols].copy()
out.loc[new.index] = new[cols]
out['track'] = out.track.map(lambda s: unicodedata.normalize('NFC', s))
out[['fraction_start', 'fraction_end']] = out[['fraction_start', 'fraction_end']].clip(0, 1)
assert len(out) == 10440 and np.isfinite(out.drop(columns='track').to_numpy()).all() and not out.track.str.contains('saudi|unknown').any()
out.rename_axis('clip_id').to_csv(sys.argv[3])
