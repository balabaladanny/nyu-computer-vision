"""Car-held-out fold: the clips of the smallest car clusters (cars.py, up to 20% of the train fold) become val_seen, the
old validation folds are set aside. Rewrites data/split.csv in place (work copy).  Run after cars.py: python hold.py"""
import pandas as pd

car, s = pd.read_csv('car.csv').set_index('clip_id').car, pd.read_csv('data/split.csv', index_col=0)
c, tr = car.reindex(s.index), s.fold == 'train'
print(pd.crosstab(s.track[tr], c[tr]).to_string())
size = c[tr].value_counts().sort_values()
held = size.index[:max(1, (size.cumsum() <= .2 * tr.sum()).sum())]
s['fold'] = s.fold.where(tr, 'x').where(~(tr & c.isin(held)), 'val_seen')
s.to_csv('data/split.csv')
print('held clusters', list(held), s.fold.value_counts().to_dict(), 'held clips per track', s.track[s.fold == 'val_seen'].value_counts().to_dict())
