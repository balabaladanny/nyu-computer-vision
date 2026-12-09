"""Pairwise ex<->ex section alignments on TEST (run-2 Cellpose-SAM ex masks), all pairs within each subject."""
import pickle, itertools, time, numpy as np, tifffile
from skimage.measure import regionprops
from p2 import data as D
from p2.exex import ex_ex_align
D.find_data_root(); ids = D.test_ids(); info = {}
for s in ids:
    ex = D.load_pair(D.region_dir(D.TEST_DIR, s))[1]
    le = tifffile.imread(f"cache/cpsam2_ex_test/{s}.tif").astype(np.int32); cnt = np.bincount(le.ravel()); small = np.flatnonzero(cnt < 31); small = small[small > 0]; le[np.isin(le, small)] = 0
    info[s] = dict(pe=np.array([(p.centroid[1], p.centroid[0]) for p in regionprops(le)]).reshape(-1, 2), shape=ex.shape)
saved = {}; t0 = time.time()
for a, b in itertools.combinations(ids, 2):
    if a.split("__")[0] != b.split("__")[0]: continue
    saved[(a, b)] = ex_ex_align(info[a]["pe"], info[a]["shape"], info[b]["pe"], info[b]["shape"])[:5]
print(len(saved), "pairs", f"{time.time()-t0:.0f}s"); pickle.dump(saved, open("analysis/exex_test_pairs.pkl", "wb"))
