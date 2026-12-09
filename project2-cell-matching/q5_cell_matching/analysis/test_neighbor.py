"""Neighbour-section template registration on TEST (run-2 masks + cellprob).  Templates = in-vivo cells paired in the
support-3 regions under the consensus refit transforms (exactly the pairs of run2_B: mutual NN tol 6, ex area >= 60)."""
import pickle, time, numpy as np, pandas as pd, tifffile
from skimage.measure import regionprops
from skimage.transform import AffineTransform
from p2 import data as D
from p2.joint import region_inputs, ex_soft_map, cv_score
from p2.register import mutual_pairs
from p2.constrained import prior_from, corner_dist, params_of
from p2.neighbor import neighbor_search
D.find_data_root(); ids = D.test_ids(); G = pickle.load(open("analysis/test_fields.pkl", "rb"))
C = pickle.load(open("analysis/consensus_fam_refit.pkl", "rb"))
IVC, EXC, PRC = "cache/cpsam2_iv_test", "cache/cpsam2_ex_test", "cache/cpsam2_ex_prob_test"
R, S = {}, {}
for sid in ids:
    iv, ex = D.load_pair(D.region_dir(D.TEST_DIR, sid))
    li = tifffile.imread(f"{IVC}/{sid}.tif").astype(np.int32); le = tifffile.imread(f"{EXC}/{sid}.tif").astype(np.int32)
    cnt = np.bincount(le.ravel()); small = np.flatnonzero(cnt < 31); small = small[small > 0]; le[np.isin(le, small)] = 0
    pi = regionprops(li); pe = regionprops(le, intensity_image=ex.astype(np.float32))
    R[sid] = region_inputs(np.array([(p.centroid[1], p.centroid[0]) for p in pi]), [p.area for p in pi], iv.shape,
                           np.array([(p.centroid[1], p.centroid[0]) for p in pe]).reshape(-1, 2), [p.mean_intensity for p in pe], ex.shape, iv)
    S[sid] = dict(area_ex=np.array([p.area for p in pe]), shape=iv.shape, off=np.array(G[sid][1], float))
def paired_field_cells(sid):
    r = R[sid]; pr, d = mutual_pairs(AffineTransform(matrix=C[sid]["T"])(r["p_iv"]), r["p_ex"], 6)
    keep = [i for (i, j), dd in zip(pr, d) if S[sid]["area_ex"][j] >= 60]
    return r["p_iv"][keep] + S[sid]["off"]
subj_of = lambda s: s.split("__")[0]; rows = []; out = {}
for subj in sorted({subj_of(s) for s in ids}):
    conf = [s for s in ids if subj_of(s) == subj and C[s]["support"] == 3]
    prior = prior_from([C[s]["T"] for s in conf]); FC = {y: paired_field_cells(y) for y in conf}
    print(subj, "prior", np.round(prior, 3), "templates", {y[-6:]: len(v) for y, v in FC.items()}, flush=True)
    for x in [s for s in ids if subj_of(s) == subj]:
        t0 = time.time(); r = R[x]; H, W = S[x]["shape"]; o = S[x]["off"]
        ex_map = ex_soft_map(tifffile.imread(f"{PRC}/{x}.tif").astype(np.float32), r["shape_ex"])
        res = []
        for y in conf:
            if y == x: continue
            P = FC[y] - o; P = P[(P[:, 0] >= 0) & (P[:, 0] < W) & (P[:, 1] >= 0) & (P[:, 1] < H)]
            b = neighbor_search(P, (H, W), r["p_ex"], ex_map, prior)
            if b: b["y"] = y; res.append(b)
        res.sort(key=lambda b: -b["z"]); b = res[0] if res else None; out[x] = res
        Tc = C[x]["T"]
        rows.append(dict(sid=x[8:], support=C[x]["support"], nb_z=round(b["z"], 1) if b else 0, nb_k=b["k"] if b else 0, nb_tmpl=b["n_tmpl"] if b else 0,
                         from_=b["y"][-6:] if b else "", second_z=round(res[1]["z"], 1) if len(res) > 1 else 0,
                         dist_to_cur=round(corner_dist(b["T"].params, Tc, (H, W)), 1) if b else np.nan,
                         nb_ang=round(params_of(b["T"].params)[0], 1) if b else np.nan, cur_ang=round(params_of(Tc)[0], 1),
                         ncv_cur=cv_score(AffineTransform(matrix=Tc), r["p_iv"], r["p_ex"]), ncv_nb=cv_score(b["T"], r["p_iv"], r["p_ex"]) if b else 0))
        print(rows[-1], f"{time.time()-t0:.0f}s", flush=True)
pickle.dump(out, open("analysis/test_neighbor.pkl", "wb"))
df = pd.DataFrame(rows); df.to_csv("analysis/test_neighbor.csv", index=False); pd.set_option("display.width", 250); print(df.to_string(index=False))
