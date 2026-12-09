"""Build a submission (or a local training-set evaluation) from cached Cellpose label maps.

python run.py --split test --iv-cache cache/iv_v1_test --ex-cache cache/ex_v1_test --out submission_v1.csv
python run.py --split val  --iv-cache cache/iv_v1_val  --ex-cache cache/ex_v1_val   (local score on validation regions)
"""
import argparse, json, os, pickle, time
import numpy as np, pandas as pd, tifffile
from pathlib import Path
from skimage.measure import regionprops
from p2 import data as D
from p2.rle import labels_to_rles_with_map
from p2.joint import joint_register, region_inputs
from p2.submit import build_submission
from p2.metric import score_region, combine, _contingency

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True, choices=["test", "val", "train"])
ap.add_argument("--iv-cache", required=True); ap.add_argument("--ex-cache", required=True)
ap.add_argument("--out", default=None)
ap.add_argument("--tol", type=float, default=5.0)
ap.add_argument("--min-pairs", type=int, default=8)
ap.add_argument("--min-score", type=float, default=3.0, help="n_pairs / chance needed to output pairs")
ap.add_argument("--min-margin", type=float, default=5.0, help="best - second candidate margin needed")
ap.add_argument("--score-key", default="ncv", choices=["n", "ncv"])
ap.add_argument("--max-dist", type=float, default=5.0, help="only output pairs with residual <= this (px)")
ap.add_argument("--min-ex-rank", type=float, default=0.25, help="drop pairs whose ex-vivo cell brightness rank is below this")
ap.add_argument("--two-pass", action="store_true")
ap.add_argument("--min-area-ex", type=int, default=31, help="drop predicted ex-vivo cells smaller than this (px)")
ap.add_argument("--min-area-iv", type=int, default=0)
ap.add_argument("--agree-margin", type=float, default=1.0, help="also accept regions with margin >= this if they agree with the field consensus (None = off)")
ap.add_argument("--agree-angle", type=float, default=3.0)
ap.add_argument("--agree-t", type=float, default=120.0)
ap.add_argument("--pair-min-area-ex", type=int, default=0, help="drop pairs whose ex-vivo cell is smaller than this (px)")
ap.add_argument("--pair-min-area-iv", type=int, default=0)
ap.add_argument("--summary-out", default=None, help="write the per-region registration summary CSV here")
ap.add_argument("--subject", default=None, help="restrict to regions of this subject (local runs)")
ap.add_argument("--pairs-out", default=None, help="dump predicted pairs (with label ids) as JSON")
ap.add_argument("--ex-prob", default=None, help="directory of Cellpose cellprob maps (<sid>.tif) to use as the ex-vivo registration signal")
ap.add_argument("--vote", action="store_true", help="multi-section voting registration (p2.propagate)")
ap.add_argument("--vote-z", type=float, default=5.0, help="min local z-score of a voted region to output pairs")
ap.add_argument("--vote-window", type=float, default=60.0)
ap.add_argument("--transform-pkl", default=None, help="sid -> dict(T 3x3, support): skip registration, use these transforms (pairs recomputed)")
ap.add_argument("--min-support", type=int, default=2)
ap.add_argument("--recompute-pairs", action="store_true", help="recompute mutual-NN pairs from the cached transforms with the current masks")
ap.add_argument("--reg-cache", default=None, help="pickle path to cache/load the registration results (joint + vote) for fast re-gating")
ap.add_argument("--accept-json", default=None, help="only these sample_ids may output pairs (in addition to the gate)")
ap.add_argument("--shrink-paired-ex", default=None, help="sigma,t: sub-pixel shrink (p2.shrink) applied ONLY to ex-vivo masks used in pairs (GT outlines of paired cells are tighter)")
ap.add_argument("--fill-iv-cache", default=None, help="masks for UNPAIRED in-vivo cells (paired cells keep --iv-cache masks)")
ap.add_argument("--fill-ex-cache", default=None, help="masks for UNPAIRED ex-vivo cells (paired cells keep --ex-cache masks)")
ap.add_argument("--pair-confirm", default=None, help="comma list of other runs (cache prefixes); drop pairs whose iv or ex mask has no IoU>0.5 match in each of them")
ap.add_argument("--pair-add-fill", action="store_true", help="also pair unpaired fill cells (mutual NN, same tol / max-dist / ex area rules)")
ap.add_argument("--grow-fill-iv", default=None, help="sigma,t: sub-pixel growth of UNPAIRED in-vivo fill cells into background only (t<0.5 grows)")
ap.add_argument("--grow-fill-ex", default=None, help="sigma,t: same for unpaired ex-vivo fill cells")
ap.add_argument("--val-only", action="store_true", help="register all regions but score only the held-out validation regions (models/iv_v2.json)")
args = ap.parse_args()
ACCEPT = set(json.load(open(args.accept_json))) if args.accept_json else None

D.find_data_root()
if args.split == "test":
    ids = D.test_ids(); root = D.TEST_DIR
else:
    ids = [os.path.basename(f)[:-4] for f in sorted(Path(args.iv_cache).glob("*.tif"))]; root = D.TRAIN_DIR
    if args.subject: ids = [i for i in ids if i.startswith(args.subject)]

def load_lab(cache, sid, shape):
    f = Path(cache) / f"{sid}.tif"
    return tifffile.imread(f).astype(np.int32) if f.exists() else np.zeros(shape, np.int32)

t0 = time.time()
regions, store = {}, {}
for sid in ids:
    rdir = D.region_dir(root, sid); iv, ex = D.load_pair(rdir)
    lab_iv, lab_ex = load_lab(args.iv_cache, sid, iv.shape), load_lab(args.ex_cache, sid, ex.shape)
    for lab, mn in ((lab_iv, args.min_area_iv), (lab_ex, args.min_area_ex)):
        if mn > 1 and lab.max() > 0:
            counts = np.bincount(lab.ravel()); small = np.flatnonzero(counts < mn); small = small[small > 0]
            if len(small): lab[np.isin(lab, small)] = 0
    pr_iv = regionprops(lab_iv, intensity_image=iv.astype(np.float32)); pr_ex = regionprops(lab_ex, intensity_image=ex.astype(np.float32))
    p_iv = np.array([(p.centroid[1], p.centroid[0]) for p in pr_iv]).reshape(-1, 2); p_ex = np.array([(p.centroid[1], p.centroid[0]) for p in pr_ex]).reshape(-1, 2)
    regions[sid] = region_inputs(p_iv, [p.area for p in pr_iv], iv.shape, p_ex, [p.mean_intensity for p in pr_ex], ex.shape, iv,
                                 orient_iv=[p.orientation for p in pr_iv], ecc_iv=[p.eccentricity for p in pr_iv], orient_ex=[p.orientation for p in pr_ex], ecc_ex=[p.eccentricity for p in pr_ex])
    if args.ex_prob:
        pf = Path(args.ex_prob) / f"{sid}.tif"
        if pf.exists(): regions[sid]["ex_prob"] = tifffile.imread(pf).astype(np.float32)
    store[sid] = dict(lab_iv=lab_iv, lab_ex=lab_ex, labels_iv=[p.label for p in pr_iv], labels_ex=[p.label for p in pr_ex], area_iv=[p.area for p in pr_iv], area_ex=[p.area for p in pr_ex])
print(f"loaded {len(ids)} regions in {time.time()-t0:.0f}s; registering jointly ...", flush=True)
t0 = time.time()
if args.transform_pkl:
    from skimage.transform import AffineTransform
    TPK = pickle.load(open(args.transform_pkl, "rb")); reg = {}
    for sid in ids:
        e = TPK.get(sid, {}); T = AffineTransform(matrix=e["T"]) if e.get("T") is not None else None
        reg[sid] = dict(T=T, pairs=np.zeros((0, 2), int), dists=np.zeros(0), n_pairs=0, z=float(e.get("support", 0)), margin=float(e.get("support", 0)), chance=0.0, score=0.0, field="-", mode=e.get("members", "-"))
    args.recompute_pairs = True; args.vote = True; args.vote_z = args.min_support
elif args.reg_cache and os.path.exists(args.reg_cache):
    reg = pickle.load(open(args.reg_cache, "rb")); print("loaded registration cache", args.reg_cache)
else:
    reg = joint_register(regions, score_key=args.score_key, tol=args.tol, two_pass=args.two_pass, agree_angle=args.agree_angle, agree_t=args.agree_t,
                         n_keep_cands=6 if args.vote else 0, verbose=True)
    if args.vote:
        from p2.fields import group_fields
        from p2.propagate import section_transforms, vote_register2
        groups = group_fields({sid: regions[sid]["iv_img"] for sid in ids})
        fields = {}
        for sid, (fid, off) in groups.items(): fields.setdefault((sid.partition("__")[0], fid), []).append(sid)
        for fkey, fsids in fields.items():
            t0_ = time.time()
            S = section_transforms({sid: D.load_pair(D.region_dir(root, sid))[1] for sid in fsids})
            V = vote_register2({sid: regions[sid] for sid in fsids}, groups, S, {sid: reg[sid].get("cands", []) for sid in fsids}, window=args.vote_window, tol=args.tol, verbose=True)
            for sid in fsids:
                R = V[sid]; R["margin"] = R["z"]; R["field"] = fkey; R["mode"] = "vote"; R.setdefault("chance", 0.0); R.setdefault("score", 0.0)
                R["joint_margin"] = reg[sid].get("margin"); R["joint_T"] = reg[sid].get("T"); reg[sid] = R
            print(f"voting for field {fkey}: {time.time()-t0_:.0f}s", flush=True)
    if args.reg_cache:
        pickle.dump({sid: {k: v for k, v in R.items() if k != "cands"} for sid, R in reg.items()}, open(args.reg_cache, "wb"))
print(f"registration in {time.time()-t0:.0f}s")

def make_prediction(sid):
    st = store[sid]; R = reg[sid]
    pairs = []  # (iv label, ex label); converted to cell ids after the optional shrink
    if args.recompute_pairs and R["T"] is not None:
        from p2.register import mutual_pairs
        pr, dd = mutual_pairs(R["T"](regions[sid]["p_iv"]), regions[sid]["p_ex"], args.tol)
        R = dict(R); R["pairs"], R["dists"], R["n_pairs"] = pr, dd, len(pr)
    if args.vote:
        ok = R["T"] is not None and R["n_pairs"] >= args.min_pairs and R.get("z", -1) >= args.vote_z
    else:
        ok = R["T"] is not None and R["n_pairs"] >= args.min_pairs and R["score"] >= args.min_score and R.get("margin", 0) >= args.min_margin
    if args.accept_json is not None and sid not in ACCEPT: ok = False
    if not args.vote and not ok and args.agree_margin is not None and R["T"] is not None and R.get("agree", False) and R.get("margin", 0) >= args.agree_margin and R["n_pairs"] >= args.min_pairs:
        ok = True
    if ok:
        w_ex = regions[sid]["w_ex"]
        for (i, j), d in zip(R["pairs"], R["dists"]):
            if args.max_dist is not None and d > args.max_dist: continue
            if w_ex[j] ** 0.5 < args.min_ex_rank: continue
            if st["area_ex"][j] < args.pair_min_area_ex or st["area_iv"][i] < args.pair_min_area_iv: continue
            pairs.append((int(st["labels_iv"][i]), int(st["labels_ex"][j])))
    if args.pair_confirm and pairs:
        def best_iou_of(lab, other):
            na, nb = int(lab.max()), int(other.max()); out = np.zeros(na + 1)
            if na == 0 or nb == 0: return out
            inter = _contingency([lab], na, [other], nb)[1:, 1:].astype(float); aa = np.bincount(lab.ravel(), minlength=na + 1)[1:]; bb = np.bincount(other.ravel(), minlength=nb + 1)[1:]
            out[1:] = (inter / (aa[:, None] + bb[None, :] - inter + 1e-9)).max(1); return out
        ok_iv = np.ones(int(st["lab_iv"].max()) + 1, bool); ok_ex = np.ones(int(st["lab_ex"].max()) + 1, bool)
        for run in args.pair_confirm.split(","):
            o_iv = load_lab(f"cache/{run}_iv_test", sid, st["lab_iv"].shape); o_ex = load_lab(f"cache/{run}_ex_test", sid, st["lab_ex"].shape).copy()
            c = np.bincount(o_ex.ravel()); sm = np.flatnonzero(c < args.min_area_ex); sm = sm[sm > 0]
            if len(sm): o_ex[np.isin(o_ex, sm)] = 0
            ok_iv &= best_iou_of(st["lab_iv"], o_iv) > 0.5; ok_ex &= best_iou_of(st["lab_ex"], o_ex) > 0.5
        pairs = [(a, b) for a, b in pairs if ok_iv[a] and ok_ex[b]]
    lab_ex = st["lab_ex"]
    if args.shrink_paired_ex and pairs:
        from p2.shrink import shrink_labels
        sg, t = map(float, args.shrink_paired_ex.split(","))
        m = np.isin(lab_ex, [b for _, b in pairs]); sh = shrink_labels(np.where(m, lab_ex, 0), sg, t)
        lab_ex = lab_ex.copy(); lab_ex[m] = 0; lab_ex[m & (sh > 0)] = sh[m & (sh > 0)]
    lab_iv = st["lab_iv"]
    def fill_unpaired(lab, fill_cache, keep_labels, min_area):
        # paired cells keep their masks; every other cell comes from the fill masks (fill cells touching a paired cell are dropped)
        fill = load_lab(fill_cache, sid, lab.shape).copy()
        if min_area > 1 and fill.max() > 0:
            c = np.bincount(fill.ravel()); sm = np.flatnonzero(c < min_area); sm = sm[sm > 0]
            if len(sm): fill[np.isin(fill, sm)] = 0
        keep = np.isin(lab, list(keep_labels)) if keep_labels else np.zeros(lab.shape, bool)
        out = np.where(keep, lab, 0).astype(np.int32)
        bad = np.unique(fill[keep]); bad = bad[bad > 0]
        if len(bad): fill[np.isin(fill, bad)] = 0
        m = (fill > 0) & (out == 0); out[m] = fill[m] + int(lab.max()) + 1
        grow = args.grow_fill_iv if lab is st["lab_iv"] else args.grow_fill_ex
        if grow:
            import cv2
            from scipy import ndimage as ndi
            sg, t = map(float, grow.split(",")); base_max = int(lab.max()) + 1
            objs = ndi.find_objects(out); best = np.zeros(out.shape, np.float32); grown = out.copy(); H, W = out.shape; pad = int(3 * sg) + 2
            for l in np.unique(out[out > base_max]) if (out > base_max).any() else []:
                sl = objs[l - 1]
                if sl is None: continue
                y0, y1 = max(sl[0].start - pad, 0), min(sl[0].stop + pad, H); x0, x1 = max(sl[1].start - pad, 0), min(sl[1].stop + pad, W)
                b = cv2.GaussianBlur((out[y0:y1, x0:x1] == l).astype(np.float32), (0, 0), sg)
                cand = (b > t) & (out[y0:y1, x0:x1] == 0) & (b > best[y0:y1, x0:x1])
                grown[y0:y1, x0:x1][cand] = l; best[y0:y1, x0:x1][cand] = b[cand]
            out = grown
        return out
    if args.fill_iv_cache: lab_iv = fill_unpaired(lab_iv, args.fill_iv_cache, {a for a, _ in pairs}, args.min_area_iv)
    if args.fill_ex_cache: lab_ex = fill_unpaired(lab_ex, args.fill_ex_cache, {b for _, b in pairs}, args.min_area_ex)
    if args.pair_add_fill and ok and args.fill_iv_cache and args.fill_ex_cache:
        from p2.register import mutual_pairs
        paired_iv = {a for a, _ in pairs}; paired_ex = {b for _, b in pairs}
        fi = [p for p in regionprops(lab_iv) if p.label not in paired_iv]; fe = [p for p in regionprops(lab_ex) if p.label not in paired_ex]
        if fi and fe:
            q_iv = np.array([(p.centroid[1], p.centroid[0]) for p in fi]); q_ex = np.array([(p.centroid[1], p.centroid[0]) for p in fe])
            pr2, dd2 = mutual_pairs(R["T"](q_iv), q_ex, args.tol)
            for (i, j), d in zip(pr2, dd2):
                if (args.max_dist is None or d <= args.max_dist) and fe[j].area >= args.pair_min_area_ex: pairs.append((fi[i].label, fe[j].label))
    rles_iv, id_iv = labels_to_rles_with_map(lab_iv, "IVP"); rles_ex, id_ex = labels_to_rles_with_map(lab_ex, "EXP")
    pairs = [[id_iv[a], id_ex[b]] for a, b in pairs if a in id_iv and b in id_ex]
    return rles_iv, rles_ex, pairs, ok

summary = []
for sid in ids:
    R = reg[sid]
    summary.append(dict(sample_id=sid, field=str(R.get("field")), mode=str(R.get("mode")), n_pairs=R["n_pairs"], chance=round(R["chance"], 1), score=round(R["score"], 1), margin=R.get("margin", 0), second=R.get("second", 0), agree=R.get("agree", False)))
pd.set_option("display.width", 220); print(pd.DataFrame(summary).to_string())
if args.summary_out: pd.DataFrame(summary).to_csv(args.summary_out, index=False)

if args.split == "test":
    preds = {sid: make_prediction(sid) for sid in ids}
    out = build_submission(lambda rdir: preds[f"{Path(rdir).parent.name}__{Path(rdir).name}"][:3], D.TEST_DIR, D.SAMPLE_CSV, args.out or "submission.csv")
    print("wrote", out, "| regions with pairs:", sum(1 for p in preds.values() if p[3]), "| total pairs:", sum(len(p[2]) for p in preds.values()))
else:
    gt = D.load_train_gt().set_index("sample_id"); scores = []; dump = {}
    score_ids = ids
    if args.val_only:
        meta = json.load(open("models/iv_v2.json")); score_ids = [i for i in ids if i in {os.path.basename(f).replace("_img.tif", "") for f in meta["val_files"]}]
        print("scoring only", len(score_ids), "validation regions")
    for sid in score_ids:
        rles_iv, rles_ex, pairs, ok = make_prediction(sid); g = gt.loc[sid]; dump[sid] = pairs
        s = score_region(dict(invivo_instances=rles_iv, exvivo_instances=rles_ex, match_pairs=pairs),
                         dict(invivo_instances=g.invivo_instances, exvivo_instances=g.exvivo_instances, match_pairs=g.match_pairs),
                         store[sid]["lab_iv"].shape, store[sid]["lab_ex"].shape)
        s["sample_id"] = sid; scores.append(s)
        print(f"{sid:<32s} PQiv {s['pq_iv']:.3f} PQex {s['pq_ex']:.3f} pairs {s['correct_pairs']}/{s['pred_pairs']}/{s['verified_pairs']} {'' if ok else '(no pairs: low confidence)'}")
    c = combine(scores); print("LOCAL:", {k: round(v, 4) for k, v in c.items()})
    if args.pairs_out: json.dump(dump, open(args.pairs_out, "w"))
    if args.out: pd.DataFrame(scores).to_csv(args.out, index=False)
