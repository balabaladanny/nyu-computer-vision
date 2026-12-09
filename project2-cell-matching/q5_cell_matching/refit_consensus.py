"""Refit each consensus cluster: affine through the union of mutual pairs (tol 5) of all agreeing methods, using the
chosen masks.  python refit_consensus.py --cons analysis/consensus_all10.pkl --iv-cache X --ex-cache Y --out Z.pkl"""
import argparse, pickle, numpy as np, tifffile
from skimage.measure import regionprops
from skimage.transform import AffineTransform, estimate_transform
from p2 import data as D
from p2.register import mutual_pairs
ap = argparse.ArgumentParser(); ap.add_argument("--cons", required=True); ap.add_argument("--iv-cache", required=True); ap.add_argument("--ex-cache", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--min-area-ex", type=int, default=31)
ap.add_argument("--methods", default="A,B,C,D,E,F,G,H,I,J", help="methods whose pickles are loaded (families: blob A,B,E,H,K | soft C,F,I,L | vote D,G,J,M)")
args = ap.parse_args(); D.find_data_root()
FAM_ALL = {"A": "blob", "B": "blob", "E": "blob", "H": "blob", "K": "blob", "C": "soft", "F": "soft", "I": "soft", "L": "soft", "D": "vote", "G": "vote", "J": "vote", "M": "vote"}
fam = {k: FAM_ALL[k] for k in args.methods.split(",")}
cons = pickle.load(open(args.cons, "rb")); M = {k: pickle.load(open(f"analysis/methods/{k}.pkl", "rb")) for k in fam}
out = {}; n_refit = 0
for sid in D.test_ids():
    e = cons[sid]; mem = e.get("members", "").split("+") if e.get("members") else []
    fams = sorted({fam[m] for m in mem}); T = e["T"]
    if len(mem) >= 2:
        iv, ex = D.load_pair(D.region_dir(D.TEST_DIR, sid))
        lab_iv = tifffile.imread(f"{args.iv_cache}/{sid}.tif").astype(np.int32); lab_ex = tifffile.imread(f"{args.ex_cache}/{sid}.tif").astype(np.int32)
        cnt = np.bincount(lab_ex.ravel()); small = np.flatnonzero(cnt < args.min_area_ex); small = small[small > 0]
        if len(small): lab_ex[np.isin(lab_ex, small)] = 0
        p_iv = np.array([(p.centroid[1], p.centroid[0]) for p in regionprops(lab_iv)]); p_ex = np.array([(p.centroid[1], p.centroid[0]) for p in regionprops(lab_ex)]).reshape(-1, 2)
        P = set()
        for m in mem:
            pr, _ = mutual_pairs(AffineTransform(matrix=M[m][sid]["T"])(p_iv), p_ex, 5); P |= {tuple(x) for x in pr}
        P = np.array(sorted(P), int).reshape(-1, 2)
        if len(P) >= 6:
            T = estimate_transform("affine", p_iv[P[:, 0]], p_ex[P[:, 1]]).params; n_refit += 1
    out[sid] = dict(T=T, support=len(fams), members=",".join(fams) + ":" + e.get("members", ""))
pickle.dump(out, open(args.out, "wb")); print(f"refit {n_refit} of {len(out)} regions ->", args.out)
