"""Dump candidate features of the cached train scenes with GT labels and report separability."""
import os, pickle, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from q5.data import parse_gt
gt = parse_gt("../participant/train_ground_truth.csv")
rows = []
for sid, (d, name) in gt.items():
    cpath = f"cache/{sid}.pkl"
    if not os.path.exists(cpath): continue
    cands = pickle.load(open(cpath, "rb"))
    for k, cl in cands.items():
        g = d[k]
        for rank, c in enumerate(cl):
            is_gt = bool(g) and abs(c["x"] - g[0]) <= 8 and abs(c["y"] - g[1]) <= 8
            rows.append(dict(scene=sid, k=k, present=g is not None, m=g[2] if g else -1, rank=rank, is_gt=is_gt, **{kk: c[kk] for kk in
                        ["x","y","ncc","ncc_hp","rms","rms_rel","rms_ratio","gain","offset","sigma","noise_q","noise_w","mean_q","mean_w","sat_q","sat_w","coarse","source","n_dup"]}))
df = pd.DataFrame(rows); df.to_csv("cache/train_features.csv", index=False)
best = df[df["rank"] == 0]
print(f"patches: {best.shape[0]}  present: {best.present.sum()}")
pres = df[df.present].groupby(["scene","k"])
print("GT among candidates:", int(pres.is_gt.any().sum()), "/", pres.ngroups, "  GT ranked first:", int(best[best.present].is_gt.sum()))
for col, sign in [("rms_ratio",-1),("rms_rel",-1),("ncc",1),("ncc_hp",1),("rms",-1)]:
    print(f"AUC best-candidate {col}: {roc_auc_score(best.present, sign*best[col]):.3f}")
print("\nbest-candidate rms_ratio by class:")
print(best.groupby("present").rms_ratio.describe().round(2))
print("\npresent patches whose GT is not ranked first:")
print(best[best.present & ~best.is_gt][["scene","k","m","x","y","rms_ratio","ncc","n_dup"]].to_string(index=False))
# macro-F1 vs threshold
def macro_f1(thr):
    p = best.rms_ratio <= thr; t = best.present
    tp = (p & t).sum(); fp = (p & ~t).sum(); fn = (~p & t).sum(); tn = (~p & ~t).sum()
    f = lambda a,b,c: 0 if a == 0 else 2*a/(2*a+b+c)
    return 0.5*(f(tp,fp,fn)+f(tn,fn,fp))
print("\nmacro-F1 vs rms_ratio threshold:")
for thr in np.arange(0.8, 2.6, 0.1): print(f"  thr={thr:.1f}: {macro_f1(thr):.3f}")
