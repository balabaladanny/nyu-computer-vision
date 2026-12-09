"""Rows of the seen head that belong to another track: each listed clip takes the track most of its sound-linked
neighbours (ncc > .97) have in the answer file; positions are left as they are (nb.py places them afterwards).
python reroute.py in.csv links.csv ids.csv out.csv"""
import sys
import pandas as pd

p, L, ids = pd.read_csv(sys.argv[1], index_col=0), pd.read_csv(sys.argv[2]), pd.read_csv(sys.argv[3]).clip_id
L = L[L.ncc > .97]
nb = pd.concat([L[['a', 'b']], L[['b', 'a']].set_axis(['a', 'b'], axis=1)])
maj = nb[nb.a.isin(ids)].assign(t=lambda d: d.b.map(p.track)).groupby('a').t.agg(lambda s: s.mode()[0])
p.loc[maj.index, 'track'] = maj
p.to_csv(sys.argv[4]); print('rerouted', len(maj), maj.value_counts().to_dict())
