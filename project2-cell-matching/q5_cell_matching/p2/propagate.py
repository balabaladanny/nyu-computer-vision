"""Multi-section voting registration.

All regions of a subject share one in-vivo field, and their ex-vivo sections are related by near-rigid
transforms that can be estimated from the images themselves (ECC on log intensity).  A registration
candidate of one section therefore predicts the registration of every other section.  Each candidate is
scored by the sum of local correlation z-scores it receives from all sections (local search around the
propagated transform), the best candidate is kept, and every section is then refined locally around its
propagated transform.
"""
import numpy as np, cv2
from skimage.transform import AffineTransform
from .joint import blob_map_w, DS, SIGMA, ex_norm_map, ex_soft_map
from .register import refine, expected_chance_pairs

SEC_DS = 0.25


# ----------------------------------------------------------------------------- section-to-section alignment
def _sec_feat(ex):
    x = cv2.resize(ex.astype(np.float32), None, fx=SEC_DS, fy=SEC_DS, interpolation=cv2.INTER_AREA)
    x = cv2.GaussianBlur(np.log1p(x), (0, 0), 2)
    return ((x - x.mean()) / (x.std() + 1e-6)).astype(np.float32)


def _ecc(a, b, inits):
    """Euclidean ECC; returns (cc, 3x3 matrix mapping a (full-res) coords -> b (full-res) coords)."""
    best = (-1.0, None)
    c = np.array([a.shape[1] / 2, a.shape[0] / 2])
    for ang in inits:
        th = np.deg2rad(ang); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], np.float32)
        W0 = np.zeros((2, 3), np.float32); W0[:, :2] = R; W0[:, 2] = c - R @ c
        try:
            cc, W1 = cv2.findTransformECC(a, b, W0, cv2.MOTION_EUCLIDEAN, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-5), None, 5)
        except cv2.error:
            continue
        if cc > best[0]:
            best = (cc, W1)
    if best[1] is None:
        return -1.0, None
    M = np.eye(3); M[:2, :2] = best[1][:, :2]; M[:2, 2] = best[1][:, 2] / SEC_DS
    return float(best[0]), M


def section_transforms(ex_imgs: dict, inits=np.arange(-40, 41, 5), robust=True):
    """{(i, j): 3x3 ex_i -> ex_j}.  robust=True replaces each direct estimate by the median over all
    one-hop paths i->k->j (evaluated on a small point set around each image centre), which rejects gross
    ECC failures."""
    sids = list(ex_imgs); feats = {s: _sec_feat(ex_imgs[s]) for s in sids}
    S = {}
    for a_i, si in enumerate(sids):
        for sj in sids[a_i + 1:]:
            cc, M = _ecc(feats[si], feats[sj], inits)
            if M is None:
                continue
            S[(si, sj)] = M; S[(sj, si)] = np.linalg.inv(M)
    for s in sids:
        S[(s, s)] = np.eye(3)
    if not robust:
        return S
    out = {}
    for si in sids:
        h, w = ex_imgs[si].shape[:2]; c = np.array([w / 2, h / 2])
        P = np.array([c, c + [150, 0], c + [0, 150], c + [-150, 0], c + [0, -150]], float)
        Ph = np.c_[P, np.ones(len(P))]
        for sj in sids:
            if si == sj:
                out[(si, sj)] = np.eye(3); continue
            preds = []
            for sk in sids:
                if (si, sk) in S and (sk, sj) in S:
                    M = S[(sk, sj)] @ S[(si, sk)]; preds.append((Ph @ M.T)[:, :2])
            if not preds:
                continue
            med = np.median(np.array(preds), axis=0)
            T = AffineTransform(); T.estimate(P, med)   # least-squares affine through the robust points
            out[(si, sj)] = T.params
    return out


# ----------------------------------------------------------------------------- local search
class LocalSearcher:
    """Correlation of the in-vivo point template against one section's ex map, cached per (angle, sx, sy)."""

    def __init__(self, region):
        self.r = region
        self.ex_map = ex_soft_map(region["ex_prob"], region["shape_ex"]) if region.get("ex_prob") is not None else ex_norm_map(region["p_ex"], region["w_ex"], region["shape_ex"])
        self.cache = {}

    def response(self, a, sx, sy):
        key = (float(round(a)), round(sx * 40) / 40, round(sy * 40) / 40)
        if key in self.cache:
            return self.cache[key]
        r = self.r; shape_iv = r["shape_iv"]
        th = np.deg2rad(key[0]); A = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ np.diag([key[1], key[2]])
        corners = np.array([[0, 0], [shape_iv[1], 0], [shape_iv[1], shape_iv[0]], [0, shape_iv[0]]], float) @ A.T
        bmin = corners.min(0) - 3 * SIGMA; bmax = corners.max(0) + 3 * SIGMA
        tshape = (int(np.ceil(bmax[1] - bmin[1])), int(np.ceil(bmax[0] - bmin[0])))
        tmpl = blob_map_w(r["p_iv"] @ A.T - bmin, r["w_iv"], tshape)
        if tmpl.shape[0] >= self.ex_map.shape[0] or tmpl.shape[1] >= self.ex_map.shape[1]:
            self.cache[key] = None; return None
        res = cv2.matchTemplate(self.ex_map, tmpl, cv2.TM_CCORR)
        out = (res, float(res.mean()), float(res.std() + 1e-9), A, bmin)
        self.cache[key] = out
        return out

    def search_multi(self, T, window=60.0, dangs=(-2.0, 0.0, 2.0), dscales=(0.0,), k=3, nms=12.0):
        """Top-k local maxima (z, 3x3) around T over angle / scale offsets, with NMS in translation."""
        A0 = T[:2, :2]; a0 = np.degrees(np.arctan2(A0[1, 0], A0[0, 0])); sx0 = float(np.hypot(A0[0, 0], A0[1, 0])); sy0 = float(np.hypot(A0[0, 1], A0[1, 1]))
        h, w = self.r["shape_iv"]; c = np.array([w / 2, h / 2]); cT = A0 @ c + T[:2, 2]
        peaks = []
        for da in dangs:
            for dsx in dscales:
                for dsy in dscales:
                    out = self.response(a0 + da, sx0 + dsx, sy0 + dsy)
                    if out is None:
                        continue
                    res, mu, sd, A, bmin = out
                    t = cT - A @ c
                    pk = (t + bmin) * DS; x0, y0 = int(round(pk[0])), int(round(pk[1])); rw = int(np.ceil(window * DS))
                    ya, yb, xa, xb = max(0, y0 - rw), min(res.shape[0], y0 + rw + 1), max(0, x0 - rw), min(res.shape[1], x0 + rw + 1)
                    if ya >= yb or xa >= xb:
                        continue
                    sub = res[ya:yb, xa:xb].copy()
                    for _ in range(k):
                        iy, ix = np.unravel_index(sub.argmax(), sub.shape); v = sub[iy, ix]
                        if not np.isfinite(v): break
                        z = (v - mu) / sd; tt = np.array([xa + ix, ya + iy]) / DS - bmin
                        M = np.eye(3); M[:2, :2] = A; M[:2, 2] = tt; peaks.append((float(z), M))
                        r_ = int(np.ceil(nms * DS)); sub[max(0, iy - r_):iy + r_ + 1, max(0, ix - r_):ix + r_ + 1] = -np.inf
        peaks.sort(key=lambda p: -p[0])
        kept = []
        for z, M in peaks:
            if all(np.linalg.norm((M[:2, :2] @ c + M[:2, 2]) - (K[:2, :2] @ c + K[:2, 2])) > nms for _, K in kept):
                kept.append((z, M))
            if len(kept) >= k: break
        return kept

    def search(self, T, window=60.0, dangs=(-2.0, 0.0, 2.0)):
        """T: 3x3 region-in-vivo -> ex.  Returns (z, 3x3 transform at the local maximum)."""
        A0 = T[:2, :2]; a0 = np.degrees(np.arctan2(A0[1, 0], A0[0, 0])); sx = float(np.hypot(A0[0, 0], A0[1, 0])); sy = float(np.hypot(A0[0, 1], A0[1, 1]))
        h, w = self.r["shape_iv"]; c = np.array([w / 2, h / 2]); cT = A0 @ c + T[:2, 2]
        best = (-np.inf, None)
        for da in dangs:
            out = self.response(a0 + da, sx, sy)
            if out is None:
                continue
            res, mu, sd, A, bmin = out
            t = cT - A @ c                       # keep the field centre at the propagated position
            pk = (t + bmin) * DS; x0, y0 = int(round(pk[0])), int(round(pk[1])); rw = int(np.ceil(window * DS))
            ya, yb, xa, xb = max(0, y0 - rw), min(res.shape[0], y0 + rw + 1), max(0, x0 - rw), min(res.shape[1], x0 + rw + 1)
            if ya >= yb or xa >= xb:
                continue
            sub = res[ya:yb, xa:xb]; iy, ix = np.unravel_index(sub.argmax(), sub.shape); z = (sub[iy, ix] - mu) / sd
            if z > best[0]:
                tt = np.array([xa + ix, ya + iy]) / DS - bmin
                M = np.eye(3); M[:2, :2] = A; M[:2, 2] = tt
                best = (float(z), M)
        return best


def _to_region(T_field, off):
    """field->ex transform to region->ex (region coords = field coords - off)."""
    M = T_field.copy(); M[:2, 2] = M[:2, 2] + M[:2, :2] @ np.asarray(off, float); return M


def _to_field(T_region, off):
    M = T_region.copy(); M[:2, 2] = M[:2, 2] - M[:2, :2] @ np.asarray(off, float); return M


def vote_register(regions: dict, groups: dict, S: dict, cands: dict, window=60.0, cap=8.0, tol=5.0, verbose=False):
    """regions: sid -> region dict (as for joint_register), groups: sid -> (field, offset),
    S: (i, j) -> 3x3 ex_i -> ex_j, cands: sid -> list of 3x3 region->ex candidate transforms.
    Returns sid -> dict(T, pairs, dists, n_pairs, z, support, anchor)."""
    sids = list(regions); searchers = {s: LocalSearcher(regions[s]) for s in sids}
    best = (-np.inf, None, None)
    for si in sids:
        for Tc in cands.get(si, []):
            Tf = _to_field(Tc, groups[si][1]); sup = 0.0; zs = {}
            for sj in sids:
                if (si, sj) not in S:
                    continue
                Tj = _to_region(S[(si, sj)] @ Tf, groups[sj][1])
                z, _ = searchers[sj].search(Tj, window=window)
                zs[sj] = z; sup += min(z, cap) if np.isfinite(z) else 0.0
            if sup > best[0]:
                best = (sup, si, Tf)
    sup, anchor, Tf = best
    if verbose:
        print(f"  vote: best support {sup:.1f} from anchor {anchor}", flush=True)
    out = {}
    for sj in sids:
        r = regions[sj]
        if anchor is None or (anchor, sj) not in S:
            out[sj] = dict(T=None, pairs=np.zeros((0, 2), int), dists=np.zeros(0), n_pairs=0, z=-np.inf, support=sup, anchor=anchor); continue
        Tj0 = _to_region(S[(anchor, sj)] @ Tf, groups[sj][1])
        z, Tl = searchers[sj].search(Tj0, window=window)
        if Tl is None:
            out[sj] = dict(T=None, pairs=np.zeros((0, 2), int), dists=np.zeros(0), n_pairs=0, z=-np.inf, support=sup, anchor=anchor); continue
        T, pairs, d = refine(AffineTransform(matrix=Tl), r["p_iv"], r["p_ex"], tols=(15, 10, 7, tol))
        chance = expected_chance_pairs(len(r["p_iv"]), r["p_ex"], T, r["shape_iv"], tol)
        out[sj] = dict(T=T, pairs=pairs, dists=d, n_pairs=len(pairs), z=z, support=sup, anchor=anchor, chance=chance,
                       score=len(pairs) / max(chance, 1e-6), T_prop=Tj0)
    return out


def _refine_best(r, peaks, tol):
    """Refine each local peak with ICP and keep the one with the most cross-validated inliers."""
    from .joint import cv_score
    best = None
    for z, M in peaks:
        T, pairs, d = refine(AffineTransform(matrix=M), r["p_iv"], r["p_ex"], tols=(15, 10, 7, tol))
        ncv = cv_score(T, r["p_iv"], r["p_ex"])
        if best is None or ncv > best["ncv"]:
            best = dict(T=T, pairs=pairs, dists=d, n_pairs=len(pairs), z=z, ncv=ncv)
    return best


def vote_register2(regions: dict, groups: dict, S: dict, cands: dict, window=60.0, z0=6.0, zacc=8.0, tol=5.0, dscales=(-0.05, 0.0, 0.05), verbose=False):
    """Thresholded support (sum of clip(z - z0, 0, 10)), then greedy growth: every region is searched around the
    propagation from each accepted region; regions with z >= zacc are accepted and become sources."""
    sids = list(regions); searchers = {s: LocalSearcher(regions[s]) for s in sids}
    best = (-np.inf, None, None)
    for si in sids:
        for Tc in cands.get(si, []):
            Tf = _to_field(Tc, groups[si][1]); sup = 0.0
            for sj in sids:
                if (si, sj) not in S: continue
                z, _ = searchers[sj].search(_to_region(S[(si, sj)] @ Tf, groups[sj][1]), window=window)
                if np.isfinite(z): sup += float(np.clip(z - z0, 0, 10))
            if sup > best[0]: best = (sup, si, Tf)
    sup, anchor, Tf0 = best
    if verbose: print(f"  vote2: best support {sup:.1f} from anchor {anchor}", flush=True)
    out = {s: None for s in sids}
    if anchor is None:
        return {s: dict(T=None, pairs=np.zeros((0, 2), int), dists=np.zeros(0), n_pairs=0, z=-np.inf, support=sup, anchor=None) for s in sids}
    sources = {anchor: Tf0}          # field-frame transforms of accepted regions
    changed = True; rounds = 0
    while changed and rounds < 4:
        changed = False; rounds += 1
        for sj in sids:
            if sj in sources and out[sj] is not None: continue
            r = regions[sj]; peaks = []
            for si, Tf in sources.items():
                if (si, sj) not in S: continue
                Tj0 = _to_region(S[(si, sj)] @ Tf, groups[sj][1])
                peaks += searchers[sj].search_multi(Tj0, window=window, dscales=dscales, k=2)
            if not peaks: continue
            peaks.sort(key=lambda p: -p[0]); res = _refine_best(r, peaks[:4], tol)
            res["anchor"] = anchor; res["support"] = sup
            if out[sj] is None or res["z"] > out[sj]["z"]:
                out[sj] = res
            if res["z"] >= zacc and sj not in sources:
                sources[sj] = _to_field(res["T"].params, groups[sj][1]); changed = True
    for sj in sids:
        if out[sj] is None:
            out[sj] = dict(T=None, pairs=np.zeros((0, 2), int), dists=np.zeros(0), n_pairs=0, z=-np.inf, support=sup, anchor=anchor)
        else:
            r = regions[sj]; out[sj]["chance"] = expected_chance_pairs(len(r["p_iv"]), r["p_ex"], out[sj]["T"], r["shape_iv"], tol) if out[sj]["T"] is not None else 0.0
            out[sj]["score"] = out[sj]["n_pairs"] / max(out[sj]["chance"], 1e-6)
    if verbose: print(f"  vote2: {len(sources)} accepted regions after {rounds} rounds", flush=True)
    return out
