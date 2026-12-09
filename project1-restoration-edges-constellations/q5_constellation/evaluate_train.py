"""Evaluate the full decision stage on the cached train scenes with the local re-implementation of the metric."""
import argparse, os, pickle, sys
import numpy as np
from q5.data import parse_gt, list_scenes, load_gray
from q5.patterns import load_patterns
from q5.decide import decide_scene, scene_threshold
from q5.metric import score_scene

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="../participant")
ap.add_argument("--cache", default="cache")
ap.add_argument("--thr", type=float, default=None)
ap.add_argument("--thr_cand", type=float, default=None)
ap.add_argument("--w_dup", type=float, default=2.0)
ap.add_argument("--w_centre", type=float, default=0.0)
ap.add_argument("--verbose", action="store_true")
a = ap.parse_args()
patterns = load_patterns(os.path.join(a.data, "patterns"))
gt = parse_gt(os.path.join(a.data, "train_ground_truth.csv"))
scenes = {s["id"]: s for s in list_scenes(a.data)}
tot = []
for sid, (d, name) in gt.items():
    cpath = os.path.join(a.cache, f"{sid}.pkl")
    if not os.path.exists(cpath):
        print(f"{sid}: no cache yet"); continue
    with open(cpath, "rb") as f:
        cands = pickle.load(f)
    pred, pname, ranking = decide_scene(cands, patterns, thr_present=a.thr, thr_cand=a.thr_cand, w_dup=a.w_dup, w_centre=a.w_centre, return_ranking=True, image=load_gray(scenes[sid]["image"]))
    thr_used, nq = scene_threshold(cands) if a.thr is None else (a.thr, float('nan'))
    s = score_scene(d, name, pred, pname)
    tot.append(s["total"])
    top = [(r["name"], r["inliers"], round(r["score"], 1)) for r in ranking[:3]]
    print(f"{sid:9s} total={s['total']:.3f} presence={s['presence']:.3f} loc={s['localization']:.3f} geo={s['geometric']:.3f} id={s['identification']:.0f} "
          f"(tp={s['tp']} fp={s['fp']} fn={s['fn']} tn={s['tn']})  thr={thr_used:.2f} nq={nq:.1f}  name={pname}  top3={top}")
    if a.verbose:
        for k in sorted(d):
            g = d[k]; p = pred.get(k); b = cands[k][0] if cands.get(k) else None
            err = np.hypot(p[0] - g[0], p[1] - g[1]) if (g and p) else None
            gi = [i for i, c in enumerate(cands[k]) if g and abs(c["x"] - g[0]) <= 8 and abs(c["y"] - g[1]) <= 8]
            flag = "" if (g is None) == (p is None) else "  <-- presence wrong"
            if err is not None and err > 12: flag += "  <-- mislocalised"
            print(f"   k={k:02d} gt={g} pred={p} err={None if err is None else round(err,1)} rms2={b['rms2'] if b else -1:.2f} rms_w={b.get('rms_w',-1) if b else -1:.2f} ncc={b['ncc'] if b else 0:.3f} gt_rank={gi[:1]} n_dup={b['n_dup'] if b else None}{flag}")
print(f"MEAN total over {len(tot)} scenes: {np.mean(tot):.4f}" if tot else "nothing evaluated")
