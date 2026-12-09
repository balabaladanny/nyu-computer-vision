"""Joint registration of all regions that share one in-vivo field.

Pass 1: blob-map correlation surfaces over an (angle, scale) grid per region; the sections of one
field share angle/scale (a few modes), so peak z-scores are summed over the field and the best
modes kept; each region picks its transform among candidates at those modes by a verification
score (cross-validated inlier count by default).
Pass 2: regions of one field also share the position of the field inside the section (frame
translation spread ~50-100 px), so a consensus translation from the confident regions is used to
re-pick (or locally re-search) the transform of the non-confident ones.
"""
import numpy as np, pandas as pd, cv2
from skimage.transform import AffineTransform, estimate_transform
from .register import refine, mutual_pairs, expected_chance_pairs
from .fields import group_fields

ANGLES = np.arange(-30, 31, 2); SCALES = np.arange(0.85, 1.101, 0.05); DS = 0.5; SIGMA = 4.0


def blob_map_w(pts, w, shape):
    H, W = int(np.ceil(shape[0] * DS)), int(np.ceil(shape[1] * DS)); m = np.zeros((H, W), np.float32)
    if len(pts):
        ix = np.clip(np.round(pts[:, 0] * DS).astype(int), 0, W - 1); iy = np.clip(np.round(pts[:, 1] * DS).astype(int), 0, H - 1)
        np.add.at(m, (iy, ix), np.asarray(w, np.float32))
    return cv2.GaussianBlur(m, (0, 0), SIGMA * DS)


def ex_norm_map(p_ex, w_ex, shape_ex):
    m = blob_map_w(p_ex, w_ex, shape_ex); return m - cv2.GaussianBlur(m, (0, 0), 40 * DS)


def ex_soft_map(prob, shape_ex, gain=1.0):
    """Continuous ex-vivo signal from the Cellpose cellprob map (logits): sigmoid -> downsample -> blur -> density-normalise."""
    p = 1.0 / (1.0 + np.exp(-gain * np.asarray(prob, np.float32)))
    H, W = int(np.ceil(shape_ex[0] * DS)), int(np.ceil(shape_ex[1] * DS))
    m = cv2.resize(p, (W, H), interpolation=cv2.INTER_AREA)
    m = cv2.GaussianBlur(m, (0, 0), max(0.5, SIGMA * DS * 0.7))
    return m - cv2.GaussianBlur(m, (0, 0), 40 * DS)


SCALE_PAIRS_ISO = [(s, s) for s in SCALES]
SCALE_PAIRS_ANISO = [(sx, sy) for sx in SCALES for sy in SCALES]


def surfaces(p_iv, w_iv, shape_iv, ex_map, angles=ANGLES, scales=None, n_peaks=6, window=None):
    """{(angle, sx, sy): (zscore, [(score, AffineTransform), ...])}; A = R(angle) diag(sx, sy).
    window=(x0,x1,y0,y1) restricts the translation of the in-vivo origin (ex coords) for the peak search."""
    scales = SCALE_PAIRS_ISO if scales is None else scales
    out = {}
    for sx, sy in scales:
        for a in angles:
            th = np.deg2rad(a); A = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ np.diag([sx, sy])
            corners = np.array([[0, 0], [shape_iv[1], 0], [shape_iv[1], shape_iv[0]], [0, shape_iv[0]]], float) @ A.T
            bmin = corners.min(0) - 3 * SIGMA; bmax = corners.max(0) + 3 * SIGMA
            tshape = (int(np.ceil(bmax[1] - bmin[1])), int(np.ceil(bmax[0] - bmin[0])))
            tmpl = blob_map_w(p_iv @ A.T - bmin, w_iv, tshape)
            if tmpl.shape[0] >= ex_map.shape[0] or tmpl.shape[1] >= ex_map.shape[1]:
                continue
            res = cv2.matchTemplate(ex_map, tmpl, cv2.TM_CCORR)
            z = float((res.max() - res.mean()) / (res.std() + 1e-9))
            r = res.copy()
            if window is not None:
                x0, x1, y0, y1 = window   # translation t = peak/DS - bmin  => peak = (t + bmin) * DS
                px0, px1 = int((x0 + bmin[0]) * DS), int((x1 + bmin[0]) * DS) + 1
                py0, py1 = int((y0 + bmin[1]) * DS), int((y1 + bmin[1]) * DS) + 1
                mask = np.zeros_like(r, dtype=bool); mask[max(0, py0):max(0, py1), max(0, px0):max(0, px1)] = True
                r[~mask] = -np.inf
            peaks = []
            for _ in range(n_peaks):
                py, px = np.unravel_index(r.argmax(), r.shape); sc = float(r[py, px])
                if not np.isfinite(sc) or sc <= 0: break
                t = np.array([px, py]) / DS - bmin
                peaks.append((sc, AffineTransform(matrix=np.array([[A[0, 0], A[0, 1], t[0]], [A[1, 0], A[1, 1], t[1]], [0, 0, 1]]))))
                r[max(0, py - 12):py + 13, max(0, px - 12):px + 13] = -np.inf
            out[(round(float(a), 3), round(float(sx), 3), round(float(sy), 3))] = (z, peaks)
    return out


def cv_score(T, p_iv, p_ex, tol=4.0, seed=0):
    rng = np.random.default_rng(seed); n = len(p_iv); tot = 0
    for fold in range(2):
        idx = rng.permutation(n); A_idx, B_idx = idx[: n // 2], idx[n // 2:]
        pairs, _ = mutual_pairs(T(p_iv[A_idx]), p_ex, 6)
        if len(pairs) < 4: continue
        Tf = estimate_transform("affine", p_iv[A_idx][pairs[:, 0]], p_ex[pairs[:, 1]])
        pb, _ = mutual_pairs(Tf(p_iv[B_idx]), p_ex, tol); tot += len(pb)
    return tot


def frame_t(T, off):
    ox, oy = off; return T.params[:2, 2] + T.params[:2, :2] @ np.array([-ox, -oy], float)


def _candidate(T0, r, score_key, tol):
    T, pairs, d = refine(T0, r["p_iv"], r["p_ex"], tols=(15, 10, 7, tol))
    c = dict(T=T, pairs=pairs, dists=d, n=len(pairs))
    c["ncv"] = cv_score(T, r["p_iv"], r["p_ex"]) if score_key == "ncv" else c["n"]
    return c


def _pick(cl, r, score_key, tol, extra=None):
    best = max(cl, key=lambda c: c[score_key])
    H, W = r["shape_iv"]; cc = np.array([[W / 2, H / 2]], float)
    others = [c for c in cl if np.linalg.norm(c["T"](cc) - best["T"](cc)) > 30]
    second = max([c[score_key] for c in others], default=0)
    chance = expected_chance_pairs(len(r["p_iv"]), r["p_ex"], best["T"], r["shape_iv"], tol)
    out = dict(T=best["T"], pairs=best["pairs"], dists=best["dists"], n_pairs=best["n"], ncv=best["ncv"], chance=chance,
               score=best["n"] / max(chance, 1e-6), margin=best[score_key] - second, second=second,
               ok=best["n"] >= max(8, 3 * chance), mode=best.get("mode"))
    if extra: out.update(extra)
    return out


def _near(k, m):
    return abs(k[0] - m[0]) <= 2.01 and abs(k[1] - m[1]) <= 0.051 and abs(k[2] - m[2]) <= 0.051


def _far(k, m):
    return abs(k[0] - m[0]) > 4.01 or abs(k[1] - m[1]) > 0.051 or abs(k[2] - m[2]) > 0.051


def joint_register(regions: dict, n_modes=6, score_key="ncv", tol=5.0, two_pass=False, conf_min=15, conf_margin=5,
                   t_window=200, aniso=True, n_peaks=4, n_own=2, agree_conf_margin=5, agree_angle=3.0, agree_t=150.0, angles=None, n_keep_cands=0, verbose=False):
    angles = ANGLES if angles is None else np.asarray(angles, float)
    """regions: {sid: dict(p_iv, w_iv, shape_iv, p_ex, w_ex, shape_ex, iv_img)} -> {sid: result dict}."""
    groups = group_fields({sid: r["iv_img"] for sid, r in regions.items()})
    fields = {}
    for sid, (fid, off) in groups.items():
        fields.setdefault((sid.partition("__")[0], fid), []).append(sid)
    ex_maps = {sid: (ex_soft_map(r["ex_prob"], r["shape_ex"]) if r.get("ex_prob") is not None else ex_norm_map(r["p_ex"], r["w_ex"], r["shape_ex"])) for sid, r in regions.items()}
    scale_pairs = SCALE_PAIRS_ANISO if aniso else SCALE_PAIRS_ISO
    surf = {sid: surfaces(r["p_iv"], r["w_iv"], r["shape_iv"], ex_maps[sid], angles=angles, scales=scale_pairs, n_peaks=n_peaks) for sid, r in regions.items()}
    results = {}
    for fkey, sids in fields.items():
        keys = set().union(*[surf[s].keys() for s in sids])
        Z = {k: sum(surf[s][k][0] for s in sids if k in surf[s]) for k in keys}
        modes = []
        for k in sorted(Z, key=lambda k: -Z[k]):
            if all(_far(k, m) for m in modes):
                modes.append(k)
            if len(modes) >= n_modes: break
        if verbose: print(f"field {fkey}: {len(sids)} regions, modes {modes}", flush=True)
        cands = {}
        for s in sids:
            r = regions[s]; cl = []
            seen = []
            own = []   # the region's own best (angle, sx, sy) cells, in case its orientation differs from the field modes
            for k in sorted(surf[s], key=lambda k: -surf[s][k][0]):
                if all(_far(k, m) for m in modes + own):
                    own.append(k)
                if len(own) >= n_own: break
            for m in modes + own:
                for k, (z, peaks) in surf[s].items():
                    if _near(k, m):
                        for sc, T0 in peaks:
                            t0 = T0.params[:2, 2]
                            if any(abs(k[0] - q[0]) <= 2.01 and np.linalg.norm(t0 - q[1]) < 6 for q in seen):
                                continue   # same start as an already refined candidate
                            seen.append((k[0], t0))
                            c = _candidate(T0, r, score_key, tol); c["mode"] = m; c["as"] = k; c["tf"] = frame_t(c["T"], groups[s][1]); cl.append(c)
            cands[s] = cl
            results[s] = _pick(cl, r, score_key, tol, extra=dict(field=fkey, pass_=1)) if cl else \
                dict(T=None, pairs=np.zeros((0, 2), int), dists=np.zeros(0), n_pairs=0, ncv=0, chance=0, score=0, margin=0, second=0, ok=False, mode=None, field=fkey, pass_=1)
            if n_keep_cands:
                results[s]["cands"] = [c["T"].params for c in sorted(cl, key=lambda c: -c[score_key])[:n_keep_cands]]
        # consensus agreement: does the region's best transform agree with confident regions of the same field?
        conf_ids = [t for t in sids if results[t]["T"] is not None and results[t]["margin"] >= agree_conf_margin]
        for s in sids:
            R = results[s]; R["agree"] = False
            if R["T"] is None: continue
            ang_s = np.degrees(np.arctan2(R["T"].params[1, 0], R["T"].params[0, 0])); tf_s = frame_t(R["T"], groups[s][1])
            others = [t for t in conf_ids if t != s]
            if len(others) < 2: continue
            for t in others:
                Rt = results[t]; ang_t = np.degrees(np.arctan2(Rt["T"].params[1, 0], Rt["T"].params[0, 0])); tf_t = frame_t(Rt["T"], groups[t][1])
                if abs(((ang_s - ang_t) + 180) % 360 - 180) <= agree_angle and np.linalg.norm(tf_s - tf_t) <= agree_t:
                    R["agree"] = True; break
        if not two_pass:
            continue
        # ---- pass 2: translation consensus per mode cluster from confident regions
        conf = [s for s in sids if results[s]["T"] is not None and results[s][score_key if score_key != "n" else "n_pairs"] >= conf_min and results[s]["margin"] >= conf_margin]
        if verbose: print(f"  confident: {len(conf)}/{len(sids)}", flush=True)
        clusters = []   # list of dict(angle, scale, tfs, sids)
        for s in conf:
            R = results[s]; a, sc = R["mode"][0], R["mode"][1:]
            placed = False
            for cl_ in clusters:
                if abs(cl_["angle"] - a) <= 4.01:
                    cl_["tfs"].append(frame_t(R["T"], groups[s][1])); cl_["sids"].append(s); placed = True; break
            if not placed:
                clusters.append(dict(angle=a, scale=sc, tfs=[frame_t(R["T"], groups[s][1])], sids=[s]))
        clusters = [c for c in clusters if len(c["sids"]) >= 2]
        for c in clusters:
            c["tf"] = np.median(np.array(c["tfs"]), axis=0)
            if verbose: print(f"  cluster angle {c['angle']} scale {c['scale']}: {len(c['sids'])} regions, tf* {np.round(c['tf'])}", flush=True)
        if not clusters:
            continue
        for s in sids:
            if s in conf: continue
            r = regions[s]; off = groups[s][1]
            near = [c for c in cands[s] if any(np.linalg.norm(c["tf"] - cl_["tf"]) < t_window and abs(c["mode"][0] - cl_["angle"]) <= 4.01 for cl_ in clusters)]
            # local re-search around each cluster consensus
            for cl_ in clusters:
                a0, (sx0, sy0) = cl_["angle"], cl_["scale"]
                for a in (a0 - 2, a0, a0 + 2):
                    for sx, sy in [(sx0, sy0), (sx0 - 0.05, sy0), (sx0 + 0.05, sy0), (sx0, sy0 - 0.05), (sx0, sy0 + 0.05)]:
                        th = np.deg2rad(a); A = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ np.diag([sx, sy])
                        t_star = cl_["tf"] + A @ np.array(off, float)   # region translation for this angle/scale
                        win = (t_star[0] - t_window, t_star[0] + t_window, t_star[1] - t_window, t_star[1] + t_window)
                        loc = surfaces(r["p_iv"], r["w_iv"], r["shape_iv"], ex_maps[s], angles=[a], scales=[(sx, sy)], n_peaks=6, window=win)
                        for k, (z, peaks) in loc.items():
                            for pk, T0 in peaks:
                                c = _candidate(T0, r, score_key, tol); c["mode"] = (a0, sx0, sy0); c["as"] = k; c["tf"] = frame_t(c["T"], off)
                                if np.linalg.norm(c["tf"] - cl_["tf"]) < t_window: near.append(c)
            if near:
                results[s] = _pick(near, r, score_key, tol, extra=dict(field=fkey, pass_=2))
    return results


def region_inputs(p_iv, area_iv, shape_iv, p_ex, mean_ex, shape_ex, iv_img, orient_iv=None, ecc_iv=None, orient_ex=None, ecc_ex=None):
    w_iv = pd.Series(area_iv).rank(pct=True).values if len(area_iv) else np.zeros(0)
    w_ex = pd.Series(mean_ex).rank(pct=True).values ** 2 if len(mean_ex) else np.zeros(0)
    n_iv, n_ex = len(w_iv), len(w_ex)
    return dict(p_iv=np.asarray(p_iv, float).reshape(-1, 2), w_iv=w_iv, shape_iv=shape_iv,
                p_ex=np.asarray(p_ex, float).reshape(-1, 2), w_ex=w_ex, shape_ex=shape_ex, iv_img=iv_img,
                orient_iv=np.asarray(orient_iv, float) if orient_iv is not None else np.zeros(n_iv), ecc_iv=np.asarray(ecc_iv, float) if ecc_iv is not None else np.zeros(n_iv),
                orient_ex=np.asarray(orient_ex, float) if orient_ex is not None else np.zeros(n_ex), ecc_ex=np.asarray(ecc_ex, float) if ecc_ex is not None else np.zeros(n_ex))
