"""Figures of the Q5 report (writes report/figs/*.png).  Run from the hand-in root AFTER `bash reproduce.sh`:
    PYTHONPATH=. python3 report/make_figures.py
Inputs: competition data (data/), model outputs (cache/, including the validation masks of region db6b8b/067f7e used in
fig_seg), the files written by reproduce.sh (analysis/consensus_final1.pkl, consensus_final2.pkl, accept_final1.json,
accept_final_v4.json, exex_test_pairs.pkl) and the submission (submission.csv, identical to expected_submission.csv).
Leaderboard scores (fig_lb, fig_plaus rings) are typed in from Kaggle: they cannot be computed locally."""
import json, pickle, os, sys
import numpy as np, pandas as pd, cv2, tifffile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle
from matplotlib.lines import Line2D
from skimage.segmentation import find_boundaries
from skimage.measure import regionprops
from skimage.transform import estimate_transform
from p2 import data as D
from p2.rle import decode_rle

OUT = "report/figs"; os.makedirs(OUT, exist_ok=True)
FINAL = next(f for f in ("final_v4.csv", "submission.csv", "expected_submission.csv") if os.path.exists(f))   # the submitted file
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6.2, "xtick.labelsize": 6.2,
                     "ytick.labelsize": 6.2, "font.family": "DejaVu Sans"})
D.find_data_root()
MAG, YEL, CYA, GRN, ORA, RED, BLU, WHT = (1, .2, 1), (1, .85, .1), (.2, .9, 1), (.2, .85, .2), (1, .6, .1), (1, .2, .2), (.3, .55, 1), (1, 1, 1)


def norm01(img, lo=1.0, hi=99.8):
    x = img.astype(np.float32); a, b = np.percentile(x, [lo, hi]); return np.clip((x - a) / max(b - a, 1e-6), 0, 1)


def rgb_with(img, layers):
    """img in [0,1]; layers = [(bool mask, rgb)] drawn in order."""
    out = np.dstack([img] * 3).astype(np.float32)
    for m, c in layers: out[m] = c
    return out


def gt_labels(inst, shape):
    lab = np.zeros(shape, np.int32); ids = {}
    for k, (name, rle) in enumerate(inst.items(), start=1):
        lab[decode_rle(rle, shape)] = k; ids[name] = k
    return lab, ids


def centroid_map(lab):
    return {p.label: (p.centroid[1], p.centroid[0]) for p in regionprops(lab)}


def bnd(lab, keep=None):
    if keep is not None: lab = np.where(np.isin(lab, list(keep)), lab, 0)
    return find_boundaries(lab, mode="inner")


def clean(lab, min_area):
    lab = lab.astype(np.int32).copy(); cnt = np.bincount(lab.ravel()); small = np.flatnonzero(cnt < min_area); small = small[small > 0]
    lab[np.isin(lab, small)] = 0; return lab


def match(pred, gt):
    """IoU of each predicted instance with its best GT instance (one-to-one for IoU > 0.5)."""
    pairs = pred.astype(np.int64) * (gt.max() + 1) + gt
    inter = np.bincount(pairs.ravel()); idx = np.flatnonzero(inter)
    pi, gi = idx // (gt.max() + 1), idx % (gt.max() + 1); inter = inter[idx]
    ap = np.bincount(pred.ravel()); ag = np.bincount(gt.ravel())
    sel = (pi > 0) & (gi > 0); pi, gi, inter = pi[sel], gi[sel], inter[sel]
    iou = inter / (ap[pi] + ag[gi] - inter)
    best_p = {}; best_g = {}
    for p, g, v in zip(pi, gi, iou):
        if v > best_p.get(p, (0, 0))[1]: best_p[p] = (g, v)
        if v > best_g.get(g, (0, 0))[1]: best_g[g] = (p, v)
    return best_p, best_g


def pq(pred, gt):
    bp, bg = match(pred, gt); tp = [v for p, (g, v) in bp.items() if v > 0.75]
    n_p = len(np.unique(pred)) - (pred.min() == 0); n_g = len(np.unique(gt)) - (gt.min() == 0)
    return sum(tp) / max(len(tp) + 0.5 * (n_p - len(tp)) + 0.5 * (n_g - len(tp)), 1e-9), len(tp), n_p, n_g


def params_of(T):
    A = np.asarray(T)[:2, :2]; rot = np.degrees(np.arctan2(A[1, 0] - A[0, 1], A[0, 0] + A[1, 1])); sc = np.sqrt(abs(np.linalg.det(A)))
    return rot, sc


def letter(ax, s):
    ax.text(0.015, 0.985, s, transform=ax.transAxes, va="top", ha="left", fontsize=8, fontweight="bold", color="k",
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))


# ----------------------------------------------------------------------------------------------------------------------
def fig_data():
    gt = D.load_train_gt().set_index("sample_id"); sid = "subject_5d294c__region_952df0"; r = gt.loc[sid]
    iv, ex = D.load_pair(D.region_dir(D.TRAIN_DIR, sid))
    liv, iid = gt_labels(r.invivo_instances, iv.shape); lex, eid = gt_labels(r.exvivo_instances, ex.shape)
    piv = [iid[a] for a, b in r.match_pairs]; pex = [eid[b] for a, b in r.match_pairs]
    civ, cex = centroid_map(liv), centroid_map(lex)
    T = estimate_transform("affine", np.array([civ[i] for i in piv]), np.array([cex[j] for j in pex]))
    res = np.linalg.norm(T(np.array([civ[i] for i in piv])) - np.array([cex[j] for j in pex]), axis=1)
    H, W = iv.shape; fov = T(np.array([[0, 0], [W, 0], [W, H], [0, H]], float))
    nv, ne = norm01(iv), norm01(ex)
    fig = plt.figure(figsize=(7.2, 4.0)); gs = fig.add_gridspec(2, 4, hspace=0.22, wspace=0.28)
    # (a) raw in-vivo, linear min-max display
    ax = fig.add_subplot(gs[0, 0]); ax.imshow(iv, cmap="gray", vmin=0, vmax=65535); ax.set_axis_off()
    ax.set_title("in-vivo, raw uint16"); letter(ax, "a")
    # (b) normalised in-vivo with GT outlines, verified-pair cells in magenta
    ax = fig.add_subplot(gs[0, 1]); ax.imshow(rgb_with(nv, [(bnd(liv), YEL), (bnd(liv, piv), MAG)])); ax.set_axis_off()
    ax.set_title("normalised + GT outlines"); letter(ax, "b")
    # (c) ex-vivo section with GT outlines and the in-vivo field of view mapped by the GT affine
    ax = fig.add_subplot(gs[0, 2]); ax.imshow(rgb_with(ne, [(cv2.dilate(bnd(lex).astype(np.uint8), np.ones((3, 3))) > 0, CYA),
                                                           (cv2.dilate(bnd(lex, pex).astype(np.uint8), np.ones((3, 3))) > 0, MAG)]))
    ax.add_patch(Polygon(fov, closed=True, fill=False, ec=YEL, lw=1.0, ls="--")); ax.set_axis_off()
    ax.set_title("ex-vivo + GT + mapped FOV"); letter(ax, "c")
    # (d) ex-vivo training tiles (512 px at x2 = 256 px here, stride 192): kept / sampled
    ax = fig.add_subplot(gs[0, 3]); ax.imshow(ne, cmap="gray"); ax.set_axis_off(); Hh, Ww = lex.shape; t, st = 256, 192
    ys = list(range(0, Hh - t + 1, st)); xs = list(range(0, Ww - t + 1, st))
    if ys[-1] + t < Hh: ys.append(Hh - t)
    if xs[-1] + t < Ww: xs.append(Ww - t)
    n_kind = {"2+": 0, "1": 0, "bg": 0}
    for y0 in ys:
        for x0 in xs:
            ly = lex[y0:y0 + t, x0:x0 + t]; ids_in, cnt = np.unique(ly[ly > 0], return_counts=True); k = int((cnt >= 15).sum())
            if k >= 2: c, kind = GRN, "2+"
            elif k == 1: c, kind = YEL, "1"
            elif ne[y0:y0 + t, x0:x0 + t].max() > 0.5: c, kind = RED, "bg"
            else: continue
            n_kind[kind] += 1; ax.add_patch(Rectangle((x0 + (t - st) / 2, y0 + (t - st) / 2), st, st, fc=c, ec=c, alpha=0.35, lw=0.5))
    ax.set_title("ex-vivo training tiles"); letter(ax, "d")
    ax.legend(handles=[Line2D([], [], color=GRN, lw=3, label=f">=2 cells: kept ({n_kind['2+']})"), Line2D([], [], color=YEL, lw=3, label=f"1 cell: p=0.5 ({n_kind['1']})"),
                       Line2D([], [], color=RED, lw=3, label=f"bright, no cell: p=0.1 ({n_kind['bg']})")], loc="lower left", framealpha=0.85, handlelength=1.0, fontsize=5)
    # (e,f) the same paired cells in both modalities: in-vivo warped into the ex-vivo frame vs ex-vivo
    cx, cy = np.mean(fov, axis=0); h = 120; x0, y0 = int(cx - h), int(cy - h)
    wv = cv2.warpAffine(nv, T.params[:2], (ex.shape[1], ex.shape[0]), flags=cv2.INTER_LINEAR)
    wl = cv2.warpAffine(liv.astype(np.float32), T.params[:2], (ex.shape[1], ex.shape[0]), flags=cv2.INTER_NEAREST).astype(np.int32)
    sl = np.s_[y0:y0 + 2 * h, x0:x0 + 2 * h]
    ax = fig.add_subplot(gs[1, 0]); ax.imshow(rgb_with(wv[sl], [(bnd(wl[sl]), YEL), (bnd(wl[sl], piv), MAG)])); ax.set_axis_off()
    ax.set_title("in-vivo, warped (zoom)"); letter(ax, "e")
    ax = fig.add_subplot(gs[1, 1]); ax.imshow(rgb_with(ne[sl], [(bnd(lex[sl]), CYA), (bnd(lex[sl], pex), MAG)])); ax.set_axis_off()
    ax.set_title("ex-vivo, same window"); letter(ax, "f")
    # (g) GT cell areas, (h) per-mouse in-vivo intensity statistics (domain shift)
    a_iv, a_ex, a_pex = [], [], []
    for s, rr in gt.iterrows():
        a_iv += [sum(int(x) for x in rle.split()[1::2]) for rle in rr.invivo_instances.values()]
        pe = {b for a, b in rr.match_pairs}
        for name, rle in rr.exvivo_instances.items():
            ar = sum(int(x) for x in rle.split()[1::2]); a_ex.append(ar)
            if name in pe: a_pex.append(ar)
    ax = fig.add_subplot(gs[1, 2]); bins = np.logspace(np.log10(10), np.log10(1000), 40)
    ax.hist(a_iv, bins=bins, histtype="step", color="tab:orange", label=f"in-vivo ({len(a_iv)})", density=True)
    ax.hist(a_ex, bins=bins, histtype="step", color="tab:blue", label=f"ex-vivo ({len(a_ex)})", density=True)
    ax.hist(a_pex, bins=bins, histtype="step", color="m", ls="--", label=f"ex-vivo, paired ({len(a_pex)})", density=True)
    ax.set_xscale("log"); ax.set_xlabel("GT cell area (px)"); ax.set_yticks([]); ax.set_ylim(0, ax.get_ylim()[1] * 1.55)
    ax.legend(loc="upper right", frameon=False, fontsize=5); letter(ax, "g"); ax.set_title("GT cell areas (training)")
    ax = fig.add_subplot(gs[1, 3]); cols = {"5d294c": "tab:blue", "b2ba5e": "tab:green", "db6b8b": "tab:purple", "78b6a7": "tab:red", "d7a97c": "tab:orange"}
    for split, ids, mk in (("train", D.train_ids(), "o"), ("test", D.test_ids(), "^")):
        for s in ids:
            v = D.load_pair(D.region_dir(D.TRAIN_DIR if split == "train" else D.TEST_DIR, s))[0].astype(np.float32)
            p1, p50, p99 = np.percentile(v, [1, 50, 99]); subj = s.split("__")[0][8:]
            ax.scatter(p50 / 1000, (p99 - p50) / p50, s=9, marker=mk, color=cols[subj], alpha=0.75, lw=0)
    ax.legend(handles=[Line2D([], [], marker="o" if k in ("5d294c", "b2ba5e", "db6b8b") else "^", ls="", color=c, label=("train " if k in ("5d294c", "b2ba5e", "db6b8b") else "test ") + k)
                       for k, c in cols.items()], loc="upper right", frameon=False, handletextpad=0.2)
    ax.set_xlabel("in-vivo median intensity (x1000)"); ax.set_ylabel("(p99 - p50) / p50"); ax.set_title("in-vivo intensity per region"); letter(ax, "h")
    fig.savefig(f"{OUT}/fig_data.png", dpi=300, bbox_inches="tight"); plt.close(fig)
    print("fig_data:", sid, "pairs", len(piv), "GT affine residual median", np.median(res), "tiles", n_kind, "params", params_of(T.params))


# ----------------------------------------------------------------------------------------------------------------------
def fig_seg():
    gt = D.load_train_gt().set_index("sample_id"); sid = "subject_db6b8b__region_067f7e"; r = gt.loc[sid]
    iv, ex = D.load_pair(D.region_dir(D.TRAIN_DIR, sid))
    liv, _ = gt_labels(r.invivo_instances, iv.shape); lex, _ = gt_labels(r.exvivo_instances, ex.shape)
    rows = [("in-vivo", iv, liv, [("Cellpose 3 (cyto3)", "cache/iv_v2_val", 0), ("Cellpose-SAM (run 2)", "cache/cpsam2_iv_val", 0)]),
            ("ex-vivo", ex, lex, [("Cellpose 3 (cyto3)", "cache/ex_v3_val_c-1_aug", 31), ("Cellpose-SAM (run 2)", "cache/cpsam2_ex_val", 31)])]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.1), gridspec_kw=dict(wspace=0.05, hspace=0.2)); stats = {}
    for i, (mod, img, glab, models) in enumerate(rows):
        n = norm01(img)
        h = 260 if mod == "in-vivo" else 320; cnt = cv2.boxFilter((glab > 0).astype(np.float32), -1, (h, h), normalize=False, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
        cnt[img.shape[0] - h + 1:, :] = -1; cnt[:, img.shape[1] - h + 1:] = -1; y0, x0 = np.unravel_index(np.argmax(cnt), cnt.shape)
        sl = np.s_[y0:y0 + h, x0:x0 + h]
        ax = axes[i, 0]; ax.imshow(rgb_with(n[sl], [(bnd(glab[sl]), YEL)])); ax.set_axis_off(); ax.set_title(f"{mod}: ground truth\n({int(glab.max())} cells in the region)"); letter(ax, "ad"[i])
        for j, (name, cache, mina) in enumerate(models):
            p = tifffile.imread(f"{cache}/{sid}.tif").astype(np.int32)
            if mina: p = clean(p, mina)
            q, ntp, npred, ngt = pq(p, glab); stats[(mod, name)] = (q, ntp, npred, ngt)
            bp, bg = match(p, glab); ps, gs_ = p[sl], glab[sl]
            tp = [k for k, (g, v) in bp.items() if v > 0.75]; near = [k for k, (g, v) in bp.items() if 0.5 < v <= 0.75]
            fp = [k for k in np.unique(p) if k > 0 and k not in tp and k not in near]; miss = [g for g in np.unique(glab) if g > 0 and bg.get(g, (0, 0))[1] <= 0.5]
            ax = axes[i, j + 1]
            ax.imshow(rgb_with(n[sl], [(bnd(gs_, miss), BLU), (bnd(ps, fp), RED), (bnd(ps, near), ORA), (bnd(ps, tp), GRN)])); ax.set_axis_off()
            ax.set_title(f"{name}\nPQ {q:.3f}, TP {ntp} / {npred} predicted"); letter(ax, "abcdef"[3 * i + j + 1])
    fig.legend(handles=[Line2D([], [], color=GRN, lw=2, label="TP (IoU > 0.75)"), Line2D([], [], color=ORA, lw=2, label="near miss (0.5-0.75)"),
                               Line2D([], [], color=RED, lw=2, label="false positive"), Line2D([], [], color=BLU, lw=2, label="missed GT cell")],
                      loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.03))
    fig.savefig(f"{OUT}/fig_seg.png", dpi=300, bbox_inches="tight"); plt.close(fig); print("fig_seg:", sid, stats)


# ----------------------------------------------------------------------------------------------------------------------
def blob(pts, shape, ds=0.5, sigma=4.0):
    H, W = int(np.ceil(shape[0] * ds)), int(np.ceil(shape[1] * ds)); m = np.zeros((H, W), np.float32)
    ix = np.clip(np.round(pts[:, 0] * ds).astype(int), 0, W - 1); iy = np.clip(np.round(pts[:, 1] * ds).astype(int), 0, H - 1)
    np.add.at(m, (iy, ix), 1.0); return cv2.GaussianBlur(m, (0, 0), sigma * ds)


def coarse_surface(p_iv, p_ex, shape_ex, angles, scales, ds=0.5):
    exm = blob(p_ex, shape_ex); exm = exm - cv2.GaussianBlur(exm, (0, 0), 40 * ds); Z = np.zeros((len(scales), len(angles)))
    for i, s in enumerate(scales):
        for j, a in enumerate(angles):
            t = np.radians(a); R = s * np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]); q = p_iv @ R.T; q = q - q.min(0) + 12
            tm = blob(q, (q[:, 1].max() + 12, q[:, 0].max() + 12)); resp = cv2.matchTemplate(exm, tm, cv2.TM_CCORR)
            med = np.median(resp); mad = np.median(np.abs(resp - med)) * 1.4826 + 1e-9; Z[i, j] = (resp.max() - med) / mad
    return Z


def submission_region(csv, sid):
    df = pd.read_csv(csv).set_index("sample_id"); r = df.loc[sid]
    return json.loads(r.invivo_instances), json.loads(r.exvivo_instances), json.loads(r.match_pairs)


def fig_reg():
    sid = "subject_d7a97c__region_2c48e1"; C = pickle.load(open("analysis/consensus_final2.pkl", "rb")); T = np.asarray(C[sid]["T"])
    iv, ex = D.load_pair(D.region_dir(D.TEST_DIR, sid))
    li = tifffile.imread(f"cache/cpsam2_iv_test/{sid}.tif").astype(np.int32); le = clean(tifffile.imread(f"cache/cpsam2_ex_test/{sid}.tif"), 31)
    p_iv = np.array(list(centroid_map(li).values())); p_ex = np.array(list(centroid_map(le).values()))
    angles = np.arange(-30, 31, 2); scales = np.round(np.arange(0.85, 1.101, 0.025), 3); Z = coarse_surface(p_iv, p_ex, ex.shape, angles, scales)
    rot, sc = params_of(T)
    inst_iv, inst_ex, pairs = submission_region(FINAL, sid)
    liv, iid = gt_labels(inst_iv, iv.shape); lex, eid = gt_labels(inst_ex, ex.shape)
    piv = [iid[a] for a, b in pairs]; pex = [eid[b] for a, b in pairs]; civ, cex = centroid_map(liv), centroid_map(lex)
    H, W = iv.shape; fov = (np.c_[np.array([[0, 0], [W, 0], [W, H], [0, H]], float), np.ones(4)] @ T.T)[:, :2]
    mapped = (np.c_[np.array([civ[k] for k in sorted(civ)]), np.ones(len(civ))] @ T.T)[:, :2]
    fig = plt.figure(figsize=(7.2, 2.0)); gs = fig.add_gridspec(1, 4, width_ratios=[1.12, 1.0, 1.0, 1.0], wspace=0.22)
    ax = fig.add_subplot(gs[0, 0]); im = ax.imshow(Z, aspect="auto", origin="lower", cmap="viridis", extent=[angles[0] - 1, angles[-1] + 1, scales[0] - 0.0125, scales[-1] + 0.0125])
    ax.plot(rot, sc, marker="x", color="r", ms=6, mew=1.5); ax.set_xlabel("rotation (deg)"); ax.set_ylabel("scale")
    ax.set_title("coarse search (peak z)"); ax.set_box_aspect(1); cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=5.5); letter(ax, "a")
    ne = norm01(ex); ax = fig.add_subplot(gs[0, 1]); ax.imshow(rgb_with(ne, [(cv2.dilate(bnd(lex).astype(np.uint8), np.ones((3, 3))) > 0, CYA)]))
    ax.add_patch(Polygon(fov, closed=True, fill=False, ec=YEL, lw=1.0, ls="--")); ax.scatter(mapped[:, 0], mapped[:, 1], s=0.6, color=YEL, lw=0)
    for j in pex: ax.add_patch(Circle(cex[j], 14, fill=False, ec=MAG, lw=0.6))
    ax.set_axis_off(); ax.set_title(f"final affine, {len(pairs)} pairs"); letter(ax, "b")
    cx, cy = np.mean([cex[j] for j in pex], axis=0); h = 110; x0, y0 = int(cx - h), int(cy - h); sl = np.s_[y0:y0 + 2 * h, x0:x0 + 2 * h]
    wv = cv2.warpAffine(norm01(iv), T[:2], (ex.shape[1], ex.shape[0]), flags=cv2.INTER_LINEAR)
    wl = cv2.warpAffine(liv.astype(np.float32), T[:2], (ex.shape[1], ex.shape[0]), flags=cv2.INTER_NEAREST).astype(np.int32)
    ax = fig.add_subplot(gs[0, 2]); ax.imshow(rgb_with(wv[sl], [(bnd(wl[sl]), YEL), (bnd(wl[sl], piv), MAG)])); ax.set_axis_off(); ax.set_title("in-vivo (warped, zoom)"); letter(ax, "c")
    ax = fig.add_subplot(gs[0, 3]); ax.imshow(rgb_with(ne[sl], [(bnd(lex[sl]), CYA), (bnd(lex[sl], pex), MAG)])); ax.set_axis_off(); ax.set_title("ex-vivo (same window)"); letter(ax, "d")
    fig.savefig(f"{OUT}/fig_reg.png", dpi=300, bbox_inches="tight"); plt.close(fig)
    print("fig_reg:", sid, "pairs", len(pairs), "rot/scale", rot, sc, "support", C[sid]["support"], C[sid].get("members"), "coarse argmax",
          angles[np.unravel_index(Z.argmax(), Z.shape)[1]], scales[np.unravel_index(Z.argmax(), Z.shape)[0]], "z", Z.max())


# ----------------------------------------------------------------------------------------------------------------------
LB_RIGHT = {"880be3", "7c48e3", "45d813"}; LB_WRONG = {"bba87a"}


def fig_plaus():
    C = pickle.load(open("analysis/consensus_final2.pkl", "rb")); C1 = pickle.load(open("analysis/consensus_final1.pkl", "rb"))
    acc = set(json.load(open("analysis/accept_final_v4.json"))); acc1 = set(json.load(open("analysis/accept_final1.json"))); ids = D.test_ids()
    P = pickle.load(open("analysis/exex_test_pairs.pkl", "rb"))
    fig = plt.figure(figsize=(7.2, 2.75)); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.0], wspace=0.34); mk = {3: "o", 2: "s", 1: "^"}
    removed = lambda s: s not in acc and s in acc1
    def style(s):
        sup = C[s]["support"]; short = s[-6:]
        if removed(s): return mk[sup], "white", "r"
        if short in LB_WRONG: return mk[sup], "white", "k"
        return mk[sup], {3: "tab:blue", 2: "tab:cyan", 1: "0.6"}[sup], "k"
    off = {"35e2d9": (-30, 4), "f24078": (3, 4), "a5f0d0": (4, -2), "fcfe79": (-28, -9), "1b3772": (4, -8), "d472db": (4, -3), "45d813": (4, 4),
           "7c48e3": (-10, 7), "880be3": (4, 5), "bba87a": (6, 3)}
    for k, (subj, xl) in enumerate([("78b6a7", (-6.5, 5.5)), ("d7a97c", (1.5, 15.5))]):
        ax = fig.add_subplot(gs[0, k]); ss = [s for s in ids if s.split("__")[0][8:] == subj]
        prm = {s: params_of(C[s]["T"]) for s in ss}; conf = [prm[s][1] for s in ss if C[s]["support"] == 3]; lo, hi = min(conf) - 0.03, max(conf) + 0.03
        ax.axhspan(lo, hi, color="0.9", zorder=0); ax.axhspan(min(conf), max(conf), color="0.78", zorder=0)
        for s in ss:
            rot, sc = prm[s]; short = s[-6:]; m, fc, ec = style(s); x = rot
            if rot < xl[0]: x = xl[0] + 0.35; m = "<"
            ax.scatter(x, sc, marker=m, s=24, facecolor=fc, edgecolor=ec, lw=0.9, zorder=3)
            if short in LB_RIGHT: ax.scatter(x, sc, marker="o", s=90, facecolor="none", edgecolor="tab:green", lw=1.1, zorder=2)
            if short in LB_WRONG: ax.scatter(x, sc, marker="o", s=90, facecolor="none", edgecolor="r", lw=1.1, zorder=2)
            if removed(s) or short in LB_RIGHT or short in LB_WRONG or short in ("1b3772", "d472db"):
                lab = short + (f" ({rot:.0f} deg)" if rot < xl[0] else ""); ax.annotate(lab, (x, sc), xytext=off.get(short, (3, 3)), textcoords="offset points", fontsize=5.3)
        if subj == "d7a97c":   # 1b3772: consensus transform -> transform chained from the confident regions
            r0, s0 = params_of(C1["subject_d7a97c__region_1b3772"]["T"]); r1, s1 = prm["subject_d7a97c__region_1b3772"]
            ax.annotate("", xy=(r1, s1), xytext=(min(r0, xl[1] - 0.3), s0), arrowprops=dict(arrowstyle="->", color="tab:purple", lw=0.9), zorder=4)
            ax.scatter(min(r0, xl[1] - 0.3), s0, marker="s", s=18, facecolor="none", edgecolor="tab:purple", lw=0.9, zorder=3)
            ax.annotate(f"1b3772 before ({r0:.0f} deg)" if r0 > xl[1] else "1b3772 before", (min(r0, xl[1] - 0.3), s0), xytext=(-62, -9), textcoords="offset points", fontsize=5.3, color="tab:purple")
        ax.set_xlim(*xl); ax.set_xlabel("rotation (deg)"); ax.set_ylabel("scale (sqrt|det A|)"); ax.set_title(f"test mouse {subj} ({len(ss)} regions)"); letter(ax, "ab"[k])
    # (c) section-to-section links of mouse d7a97c (ex-vivo sections sharing cells), used for chain propagation
    ax = fig.add_subplot(gs[0, 2]); ss = [s for s in ids if "d7a97c" in s]; n = len(ss); ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + np.pi / 2
    pos = {s: (np.cos(a), np.sin(a)) for s, a in zip(ss, ang)}; n_e = 0
    for (a, b), cands in P.items():
        if a in pos and b in pos and cands and cands[0]["shared"] >= 19:
            sh = cands[0]["shared"]; n_e += 1; ax.plot(*zip(pos[a], pos[b]), color="tab:blue", lw=0.3 + sh / 30, zorder=1, alpha=0.6)
    for s in ss:
        m, fc, ec = style(s); short = s[-6:]
        if short in LB_RIGHT: ec = "tab:green"
        ax.scatter(*pos[s], s=36, marker=m, facecolor=fc, edgecolor=ec, lw=1.0, zorder=3)
        ax.text(1.3 * pos[s][0], 1.22 * pos[s][1], short, fontsize=5.0, ha="center", va="center")
    ax.set_xlim(-1.55, 1.55); ax.set_ylim(-1.38, 1.38); ax.set_aspect("equal"); ax.set_axis_off(); letter(ax, "c")
    ax.set_title(f"d7a97c: {n_e} section links\n(>= 19 shared ex-vivo cells)")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc="tab:blue", mec="k", label="3 families agree"), Line2D([], [], marker="s", ls="", mfc="tab:cyan", mec="k", label="2 families"),
                        Line2D([], [], marker="^", ls="", mfc="0.6", mec="k", label="1 family"), Line2D([], [], marker="o", ls="", mfc="white", mec="r", label="pairs removed by the rule"),
                        Line2D([], [], marker="o", ls="", mfc="none", mec="tab:green", ms=7, label="LB probe: correct"), Line2D([], [], marker="o", ls="", mfc="none", mec="r", ms=7, label="LB probe: wrong (no pairs)"),
                        Rectangle((0, 0), 1, 1, fc="0.78", label="scale range of 3-family regions"), Rectangle((0, 0), 1, 1, fc="0.9", label="+- 0.03 (plausible)")],
               loc="lower center", ncol=4, fontsize=5.6, frameon=False, bbox_to_anchor=(0.5, -0.13), handletextpad=0.3, columnspacing=1.2)
    fig.savefig(f"{OUT}/fig_plaus.png", dpi=300, bbox_inches="tight"); plt.close(fig)
    for subj in ["78b6a7", "d7a97c"]:
        ss = [s for s in ids if subj in s]; print(subj, [(s[-6:], C[s]["support"], tuple(np.round(params_of(C[s]["T"]), 3)), s in acc) for s in ss])
    print("1b3772 before", params_of(C1["subject_d7a97c__region_1b3772"]["T"]), "after", params_of(C["subject_d7a97c__region_1b3772"]["T"]))


# ----------------------------------------------------------------------------------------------------------------------
LB = [  # (date, file, public score, short label) - the public-leaderboard history of the files that changed the method
    ("09-24", "v1", 0.30965, "cyto3 masks + joint registration"),
    ("09-24", "v1c", 0.38559, "cyto3 iv_v2, ex cellprob -1"),
    ("09-29", "cons2", 0.42392, "4-method consensus"),
    ("09-29", "cons2_relax", 0.42708, "pair tol 6 px"),
    ("09-30", "cpsam_fam1", 0.49380, "Cellpose-SAM + 10 methods"),
    ("09-30", "next_B", 0.50461, "refit through agreeing methods"),
    ("09-30", "run2_B", 0.51427, "run-2 masks"),
    ("10-01", "final1", 0.52078, "LB-verified region decisions"),
    ("10-07", "final1_fill", 0.52545, "run-1 masks for unpaired cells"),
    ("10-08", "fill_v2of2", 0.52953, "3-run agreement for unpaired cells"),
    ("10-09", "final_v4", 0.53407, "plausibility rule (final)"),
]
LB_REJ = [("10-01", "align2_excl", 0.5037, 6), ("09-30", "run2_B_shrink", 0.41896, 6), ("10-07", "r3", 0.50908, 7), ("10-08", "exgrow8", 0.52388, 9), ("10-08", "pairs_conf", 0.52608, 9)]


def fig_lb():
    fig, ax = plt.subplots(figsize=(7.2, 2.1)); x = np.arange(len(LB)); y = [s for _, _, s, _ in LB]
    ax.plot(x, y, "-o", color="tab:blue", ms=3.5, lw=1.2, zorder=3)
    for i, (d, f, s, lab) in enumerate(LB):
        ax.annotate(f"{s:.5f}", (i, s), xytext=(0, 6 if i != 3 else -11), textcoords="offset points", ha="center", fontsize=5.6)
    ax.axhline(0.42590, color="0.4", ls="--", lw=0.8); ax.text(len(LB) - 0.6, 0.4273, "host baseline 0.42590", fontsize=5.5, color="0.3", ha="right", va="bottom")
    ax.set_xticks(x); ax.set_xticklabels([f"{f}\n{d}" for d, f, _, _ in LB], fontsize=5.2); ax.set_ylabel("public leaderboard score")
    ax.set_ylim(0.28, 0.56); ax.set_xlim(-0.5, len(LB) - 0.5); ax.grid(axis="y", color="0.9", lw=0.6)
    fig.savefig(f"{OUT}/fig_lb.png", dpi=300, bbox_inches="tight"); plt.close(fig)


def final_stats():
    df = pd.read_csv(FINAL); n_iv = sum(len(json.loads(x)) for x in df.invivo_instances); n_ex = sum(len(json.loads(x)) for x in df.exvivo_instances)
    npairs = [len(json.loads(x)) for x in df.match_pairs]; print(f"{FINAL}:", len(df), "regions;", n_iv, "in-vivo masks;", n_ex, "ex-vivo masks;", sum(npairs), "pairs in", sum(np.array(npairs) > 0), "regions")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["data", "seg", "reg", "plaus", "lb", "stats"]
    for t in todo: {"data": fig_data, "seg": fig_seg, "reg": fig_reg, "plaus": fig_plaus, "lb": fig_lb, "stats": final_stats}[t]()
