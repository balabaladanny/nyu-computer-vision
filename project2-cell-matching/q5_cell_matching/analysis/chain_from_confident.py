"""Propagate transforms from the support-3 (confident) regions of a mouse through the strongest ex<->ex section links
(widest path, links with >= 19 shared cells), refining each hop by ICP on the target region's own cells.
Prints, per reached region, the propagated transform vs the current one; --region R --out F writes a transform pickle
where region R takes its propagated transform (everything else unchanged)."""
import argparse, pickle, heapq, copy, numpy as np, tifffile
from skimage.measure import regionprops
from skimage.transform import AffineTransform
from p2 import data as D
from p2.joint import cv_score
from p2.register import refine
from p2.constrained import params_of, corner_dist
from p2.chain import edge, shift
ap = argparse.ArgumentParser(); ap.add_argument("--base", default="analysis/consensus_final1.pkl"); ap.add_argument("--region", default=None); ap.add_argument("--out", default=None)
args = ap.parse_args(); D.find_data_root(); ids = D.test_ids()
G = pickle.load(open("analysis/test_fields.pkl", "rb")); C = pickle.load(open(args.base, "rb")); P = pickle.load(open("analysis/exex_test_pairs.pkl", "rb"))
S = {}
for sid in ids:
    li = tifffile.imread(f"cache/cpsam2_iv_test/{sid}.tif").astype(np.int32); le = tifffile.imread(f"cache/cpsam2_ex_test/{sid}.tif").astype(np.int32)
    cnt = np.bincount(le.ravel()); sm = np.flatnonzero(cnt < 31); sm = sm[sm > 0]; le[np.isin(le, sm)] = 0
    S[sid] = dict(p_iv=np.array([(p.centroid[1], p.centroid[0]) for p in regionprops(li)]), p_ex=np.array([(p.centroid[1], p.centroid[0]) for p in regionprops(le)]), shape=li.shape)
out = {}
for subj in sorted({s.split("__")[0] for s in ids}):
    ss = [s for s in ids if s.startswith(subj)]; conf = [s for s in ss if C[s]["support"] == 3]
    best = {s: (10**9, np.asarray(C[s]["T"]), [s[-6:]]) for s in conf}; heap = [(-10**9, s) for s in conf]; done = set()
    while heap:
        w, y = heapq.heappop(heap); w = -w
        if y in done: continue
        done.add(y)
        for x in ss:
            if x in done: continue
            Sm, sh = edge(P, y, x)
            if Sm is None or sh < 19: continue
            if x not in best or min(w, sh) > best[x][0]:
                Tx = Sm @ best[y][1] @ shift(np.asarray(G[x][1], float) - np.asarray(G[y][1], float))
                Tx = refine(AffineTransform(matrix=Tx), S[x]["p_iv"], S[x]["p_ex"], tols=(20, 14, 10, 7, 5))[0].params
                best[x] = (min(w, sh), Tx, best[y][2] + [x[-6:]]); heapq.heappush(heap, (-min(w, sh), x))
    for x, (w, Tx, path) in best.items():
        if x in conf: continue
        ncv_new = cv_score(AffineTransform(matrix=Tx), S[x]["p_iv"], S[x]["p_ex"]); ncv_cur = cv_score(AffineTransform(matrix=C[x]["T"]), S[x]["p_iv"], S[x]["p_ex"])
        out[x] = Tx
        print(f"{x[8:]}: path {'>'.join(path)} | propagated {params_of(Tx)[0]:.1f} deg ncv {ncv_new} | current {params_of(C[x]['T'])[0]:.1f} deg ncv {ncv_cur} support {C[x]['support']} | {corner_dist(Tx, C[x]['T'], S[x]['shape']):.0f} px apart")
if args.region and args.out:
    F = copy.deepcopy(C); r = [s for s in ids if s.endswith(args.region)][0]; F[r] = dict(C[r]); F[r]["T"] = out[r]; F[r]["members"] = "chain_from_confident"
    pickle.dump(F, open(args.out, "wb")); print("wrote", args.out, "with", r[8:], "replaced")
