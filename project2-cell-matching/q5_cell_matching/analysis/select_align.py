"""Alignment refinement for weakly supported regions (support <= 2): candidates = neighbour-section templates
(analysis/test_neighbor.pkl) + chain links through ex<->ex section alignments (analysis/exex_test_pairs.pkl);
a region's transform is replaced when a candidate's cross-validated inlier count beats the current one by >= margin.
Final submission used: --margin 2 (no ICP) -> analysis/consensus_fam_refit_align2.pkl (only d472db is kept from it)."""
import argparse, pickle, copy, numpy as np, tifffile
from skimage.measure import regionprops
from skimage.transform import AffineTransform
from p2 import data as D
from p2.joint import cv_score
from p2.constrained import corner_dist, params_of
from p2.select import select_iter
from p2.register import refine
ap = argparse.ArgumentParser(); ap.add_argument("--margin", type=int, default=2); ap.add_argument("--icp", action="store_true")
ap.add_argument("--out", default="analysis/consensus_fam_refit_align2.pkl"); args = ap.parse_args()
D.find_data_root(); ids = D.test_ids(); G = pickle.load(open("analysis/test_fields.pkl", "rb"))
C = pickle.load(open("analysis/consensus_fam_refit.pkl", "rb")); NB = pickle.load(open("analysis/test_neighbor.pkl", "rb")); PAIRS = pickle.load(open("analysis/exex_test_pairs.pkl", "rb"))
S = {}
for sid in ids:
    li = tifffile.imread(f"cache/cpsam2_iv_test/{sid}.tif").astype(np.int32); le = tifffile.imread(f"cache/cpsam2_ex_test/{sid}.tif").astype(np.int32)
    cnt = np.bincount(le.ravel()); small = np.flatnonzero(cnt < 31); small = small[small > 0]; le[np.isin(le, small)] = 0
    S[sid] = dict(p_iv=np.array([(p.centroid[1], p.centroid[0]) for p in regionprops(li)]).reshape(-1, 2), p_ex=np.array([(p.centroid[1], p.centroid[0]) for p in regionprops(le)]).reshape(-1, 2), shape=li.shape)
ncv = lambda sid, T: cv_score(AffineTransform(matrix=T), S[sid]["p_iv"], S[sid]["p_ex"])
base = {s: np.asarray(C[s]["T"]) for s in ids}; sup = {s: C[s]["support"] for s in ids}
nb_c = {x: [c["T"].params for c in NB.get(x, [])[:3]] for x in ids}
def icp(x, T):
    Ti, _, _ = refine(AffineTransform(matrix=T), S[x]["p_iv"], S[x]["p_ex"], tols=(20, 14, 10, 7, 5)); return Ti.params
T, log = select_iter(ids, base, sup, nb_c, PAIRS, {s: G[s][1] for s in ids}, ncv, margin=args.margin, min_ncv=8, max_rounds=4, refine_fn=icp if args.icp else None)
new = copy.deepcopy(C)
for r, x, k, a, b in log:
    new[x] = dict(C[x]); new[x]["T"] = T[x]; new[x]["members"] = f"align2:{k}"
    print(f"round {r}: {x[8:]} support {sup[x]} via {k}: ncv {a} -> {b} | moved {corner_dist(T[x], base[x], S[x]['shape']):.0f} px | angle {params_of(base[x])[0]:.1f} -> {params_of(T[x])[0]:.1f}")
pickle.dump(new, open(args.out, "wb")); print("wrote", args.out)
