"""Masks for the UNPAIRED cells (paired cells keep run-2 masks inside run.py --fill-*): run-1 cells that BOTH run 2 and
run 3 also detect (best IoU > --iou with each).  --mode t (default, used in fill_v2of2) | mv (majority-vote shapes) |
add (also add cells run 2 and run 3 agree on but run 1 lacks).  Writes cache/fill_<tag>_{iv,ex}_test."""
import argparse, os, numpy as np, tifffile
from p2.metric import _contingency
from p2 import data as D
ap = argparse.ArgumentParser(); ap.add_argument("--iou", type=float, default=0.5); ap.add_argument("--mode", default="t", choices=["t", "mv", "add"])
ap.add_argument("--tag", default="v2of2"); ap.add_argument("--runs", default="cpsam,cpsam2,r3x3", help="run 1, run 2, run 3 cache prefixes"); args = ap.parse_args()
D.find_data_root(); ids = D.test_ids(); r1, r2, r3 = args.runs.split(",")
def clean(lab, min_area):
    lab = lab.astype(np.int32).copy()
    if min_area:
        c = np.bincount(lab.ravel()); sm = np.flatnonzero(c < min_area); sm = sm[sm > 0]; lab[np.isin(lab, sm)] = 0
    _, inv = np.unique(lab, return_inverse=True); return inv.reshape(lab.shape).astype(np.int32)
def iou_mat(a, b):
    na, nb = int(a.max()), int(b.max())
    if na == 0 or nb == 0: return np.zeros((na, nb))
    inter = _contingency([a], na, [b], nb)[1:, 1:].astype(float); aa = np.bincount(a.ravel(), minlength=na + 1)[1:]; bb = np.bincount(b.ravel(), minlength=nb + 1)[1:]
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)
for kind, ma in (("iv", 0), ("ex", 31)):
    od = f"cache/fill_{args.tag}_{kind}_test"; os.makedirs(od, exist_ok=True); n = 0
    for s in ids:
        a, b, c = [clean(tifffile.imread(f"cache/{r}_{kind}_test/{s}.tif"), ma) for r in (r1, r2, r3)]
        Iab, Iac = iou_mat(a, b), iou_mat(a, c); na = int(a.max())
        bab = Iab.max(1) if Iab.size else np.zeros(na); bac = Iac.max(1) if Iac.size else np.zeros(na)
        keep = (bab > args.iou) & (bac > args.iou)
        if args.mode == "t":
            out = np.where(np.r_[False, keep][a], a, 0)
        elif args.mode == "mv":
            jb = Iab.argmax(1) + 1 if Iab.size else np.zeros(na, int); jc = Iac.argmax(1) + 1 if Iac.size else np.zeros(na, int); out = np.zeros(a.shape, np.int32)
            for i in np.flatnonzero(keep):
                px = (((a == i + 1).astype(np.int8) + (b == jb[i]) + (c == jc[i])) >= 2) & (out == 0)
                if px.sum() >= (15 if kind == "iv" else 31): out[px] = i + 1
        else:
            out = np.where(np.r_[False, keep][a], a, 0); Ibc = iou_mat(b, c); nxt = na + 1
            if Ibc.size:
                bbc = Ibc.max(1); bba = Iab.max(0) if Iab.size else np.zeros(int(b.max()))
                for j in np.flatnonzero((bbc > 0.5) & (bba < 0.3)):
                    px = (b == j + 1) & (out == 0)
                    if px.sum() >= (15 if kind == "iv" else 31): out[px] = nxt; nxt += 1
        tifffile.imwrite(f"{od}/{s}.tif", out.astype(np.uint16), compression="zlib"); n += len(np.unique(out)) - 1
    print(f"{od}: {n} cells")
