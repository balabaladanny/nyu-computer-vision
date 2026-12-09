"""Run one registration method on the test set and cache its per-region transforms.
python register_method.py --name A --iv-cache cache/iv_v2_test --ex-cache cache/ex_v2_test_c-1 [--ex-prob DIR] [--vote]
-> analysis/methods/<name>.pkl : sid -> dict(T=3x3 or None, conf=margin or z)"""
import argparse, os, pickle, time, numpy as np, tifffile
from skimage.measure import regionprops
from p2 import data as D
from p2.joint import joint_register, region_inputs
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--iv-cache", required=True); ap.add_argument("--ex-cache", required=True)
ap.add_argument("--ex-prob", default=None); ap.add_argument("--vote", action="store_true"); ap.add_argument("--min-area-ex", type=int, default=31); ap.add_argument("--out-dir", default="analysis/methods")
args = ap.parse_args(); D.find_data_root(); ids = D.test_ids(); os.makedirs(args.out_dir, exist_ok=True)
regions = {}
for sid in ids:
    iv, ex = D.load_pair(D.region_dir(D.TEST_DIR, sid))
    lab_iv = tifffile.imread(f"{args.iv_cache}/{sid}.tif").astype(np.int32); lab_ex = tifffile.imread(f"{args.ex_cache}/{sid}.tif").astype(np.int32)
    cnt = np.bincount(lab_ex.ravel()); small = np.flatnonzero(cnt < args.min_area_ex); small = small[small > 0]
    if len(small): lab_ex[np.isin(lab_ex, small)] = 0
    pr_iv = regionprops(lab_iv, intensity_image=iv.astype(np.float32)); pr_ex = regionprops(lab_ex, intensity_image=ex.astype(np.float32))
    r = region_inputs(np.array([(p.centroid[1], p.centroid[0]) for p in pr_iv]), [p.area for p in pr_iv], iv.shape,
                      np.array([(p.centroid[1], p.centroid[0]) for p in pr_ex]).reshape(-1, 2), [p.mean_intensity for p in pr_ex], ex.shape, iv)
    if args.ex_prob: r["ex_prob"] = tifffile.imread(f"{args.ex_prob}/{sid}.tif").astype(np.float32)
    regions[sid] = r
t0 = time.time(); R = joint_register(regions, n_keep_cands=6 if args.vote else 0)
out = {s: dict(T=R[s]["T"].params if R[s]["T"] is not None else None, conf=float(R[s].get("margin", 0) or 0)) for s in ids}
if args.vote:
    from p2.fields import group_fields
    from p2.propagate import section_transforms, vote_register2
    groups = group_fields({s: regions[s]["iv_img"] for s in ids}); fields = {}
    for s, (fid, off) in groups.items(): fields.setdefault((s.partition("__")[0], fid), []).append(s)
    for fk, fs in fields.items():
        S = section_transforms({s: D.load_pair(D.region_dir(D.TEST_DIR, s))[1] for s in fs})
        V = vote_register2({s: regions[s] for s in fs}, groups, S, {s: R[s].get("cands", []) for s in fs})
        for s in fs: out[s] = dict(T=V[s]["T"].params if V[s]["T"] is not None else None, conf=float(V[s]["z"]) if np.isfinite(V[s]["z"]) else 0.0)
pickle.dump(out, open(f"{args.out_dir}/{args.name}.pkl", "wb")); print(f"method {args.name}: {time.time()-t0:.0f}s ->", f"{args.out_dir}/{args.name}.pkl")
