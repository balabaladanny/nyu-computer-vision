"""Constellation identification: exhaustive 2-point similarity hypotheses (both handedness) between pattern nodes and
recovered star positions, one-to-one inlier counting, least-squares refit, chance-corrected score and soft priors.
Each patch may contribute several candidate positions; a pattern fit may use at most one candidate per patch."""
import numpy as np
from math import comb

TOL_HYP = 30.0     # px, hypothesis screening tolerance
TOL_FIT = 20.0     # px, inlier tolerance after refit (measured pattern-fit residuals are 6-10 px)
SMIN, SMAX = 1.5, 12.0   # plausible pattern->image scale (patterns are ~400 px, figures span ~500-2500 px)


def _one_to_one(T, Pz, pid, tol, penalty=None):
    """Greedy nearest-pairs-first matching between transformed nodes T (m,) and points Pz (n,), at most one point per
    patch id and one node per point. `penalty` (n,) is added to the distance for ordering only, so a patch's best
    candidate wins over its secondary candidates. Returns list of (node_i, point_j, dist)."""
    d = np.abs(T[:, None] - Pz[None, :])
    order = np.argsort(d + (penalty[None, :] if penalty is not None else 0.0), axis=None)
    used_n, used_pid, pairs = set(), set(), []
    for idx in order:
        i, j = divmod(int(idx), d.shape[1])
        if d[i, j] >= tol:
            break
        if i in used_n or pid[j] in used_pid:
            continue
        used_n.add(i); used_pid.add(pid[j]); pairs.append((i, j, float(d[i, j])))
    return pairs


def _distance_map(P, res=4, size=3000, pad=200):
    """Low-resolution map of the distance to the nearest point (cv2.distanceTransform), used to score millions of
    hypotheses with a gather instead of an (h, m, n) distance tensor."""
    import cv2
    W = int((size + 2 * pad) / res) + 1
    img = np.ones((W, W), np.uint8)
    xi = np.clip(((P[:, 0] + pad) / res).round().astype(int), 0, W - 1)
    yi = np.clip(((P[:, 1] + pad) / res).round().astype(int), 0, W - 1)
    img[yi, xi] = 0
    dm = cv2.distanceTransform(img, cv2.DIST_L2, 5) * res
    return dm, res, pad, W


def _hypotheses(Pz, Qz, tol, smin, smax, topk, dmap=None):
    """All 2-node / 2-point similarity hypotheses; keep the topk by rough inlier count."""
    n, m = len(Pz), len(Qz)
    ii, jj = np.triu_indices(n, 1)
    ai, aj = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    msk = ai != aj; ai, aj = ai[msk], aj[msk]
    dq = (Qz[aj] - Qz[ai])[None, :]
    dp = (Pz[jj] - Pz[ii])[:, None]
    A = dp / dq
    s = np.abs(A)
    ok = (s >= smin) & (s <= smax)
    if not ok.any():
        return []
    pi, qi = np.nonzero(ok)
    A = A[pi, qi]
    B = Pz[ii[pi]] - A * Qz[ai[qi]]
    cands = []
    if dmap is not None:
        dm, res, pad, W = dmap
    for c in range(0, len(A), 50000):
        Ac, Bc = A[c:c + 50000], B[c:c + 50000]
        T = Ac[:, None] * Qz[None, :] + Bc[:, None]
        if dmap is not None:
            xi = np.clip(((T.real + pad) / res).round().astype(np.int32), 0, W - 1)
            yi = np.clip(((T.imag + pad) / res).round().astype(np.int32), 0, W - 1)
            dmin = dm[yi, xi]
        else:
            dmin = np.abs(T[:, :, None] - Pz[None, None, :]).min(axis=2)
        inl = (dmin < tol).sum(axis=1)
        top = np.argpartition(-inl, min(topk, len(inl) - 1))[:topk] if len(inl) > topk else np.arange(len(inl))
        cands += [(int(inl[b]), Ac[b], Bc[b]) for b in top]
    cands.sort(key=lambda c: -c[0])
    return cands[:topk]


def _refit(Pz, pid, Qz, A, B, tol, iters=3, penalty=None):
    for _ in range(iters):
        pairs = _one_to_one(A * Qz + B, Pz, pid, tol, penalty)
        if len(pairs) < 2:
            return A, B, pairs
        q = Qz[[p[0] for p in pairs]]; p = Pz[[p[1] for p in pairs]]
        M = np.stack([q, np.ones_like(q)], 1)
        A, B = np.linalg.lstsq(M, p, rcond=None)[0]
    pairs = _one_to_one(A * Qz + B, Pz, pid, tol, penalty)
    return A, B, pairs


def chance_inliers(m, n, area, n_hyp, tol=TOL_FIT):
    """Expected maximum inlier count of a random point set: 2 + largest k with n_hyp * C(m-2,k) * p^k >= 0.5."""
    if m < 3:
        return float(m)
    p = min(1.0, n * np.pi * tol ** 2 / max(area, 1.0))
    k = 0
    while k < m - 2 and n_hyp * comb(m - 2, k + 1) * p ** (k + 1) >= 0.5:
        k += 1
    return 2.0 + k


def _affine_refit(P, pid, Q, pairs, tol, penalty=None, max_aniso=1.6, iters=2):
    """Refit an affine map (6 dof) on the inlier pairs of a similarity fit; patterns are schematic and their aspect
    ratio is not guaranteed. Kept only if the anisotropy stays moderate. Returns (T_nodes (m,2), pairs) or None."""
    for _ in range(iters):
        if len(pairs) < 5:
            return None
        src = np.array([Q[i] for i, _, _ in pairs]); dst = np.array([P[j] for _, j, _ in pairs])
        M = np.hstack([src, np.ones((len(src), 1))])
        try:
            X, _, _, _ = np.linalg.lstsq(M, dst, rcond=None)   # (3,2)
        except np.linalg.LinAlgError:
            return None
        Lm = X[:2, :].T
        sv = np.linalg.svd(Lm, compute_uv=False)
        if sv[1] <= 0 or sv[0] / sv[1] > max_aniso:
            return None
        T = np.hstack([Q, np.ones((len(Q), 1))]) @ X
        Tz = T[:, 0] + 1j * T[:, 1]; Pz = P[:, 0] + 1j * P[:, 1]
        pairs = _one_to_one(Tz, Pz, pid, tol, penalty)
    return T, pairs


def fit_pattern(P, pid, Q, topk=40, tol_hyp=TOL_HYP, tol_fit=TOL_FIT, penalty=None, extra_score=None, n_keep=8, hyp_extra=None):
    """P (n,2) candidate points with patch ids pid (n,), Q (m,2) pattern nodes.
    Returns dict(inliers, rms, scale, refl, A, B, pairs, n_hyp, ...) for the best similarity (either handedness).
    extra_score(nodes_xy) -> float may add evidence beyond the patch inliers (e.g. bright-star support); the n_keep best
    refits by inlier count are re-ranked by inliers + extra_score."""
    Pz = P[:, 0] + 1j * P[:, 1]
    # hypotheses may also be generated from extra points (bright stars of the image) so that a figure is found even
    # when few of its stars were issued as queries; inliers are still counted on the query points only
    P_hyp = np.vstack([P, hyp_extra]) if hyp_extra is not None and len(hyp_extra) else P
    Pz_hyp = P_hyp[:, 0] + 1j * P_hyp[:, 1]
    fits = []
    n_hyp_total = 0
    dmap = _distance_map(P_hyp)
    for refl in (False, True):
        Qz = (Q[:, 0] - 1j * Q[:, 1]) if refl else (Q[:, 0] + 1j * Q[:, 1])
        hyps = _hypotheses(Pz_hyp, Qz, tol_hyp, SMIN, SMAX, topk * (2 if hyp_extra is not None else 1), dmap=dmap)
        n_hyp_total += len(Pz) * (len(Pz) - 1) // 2 * len(Qz) * (len(Qz) - 1)
        seen = set()
        for inl0, A, B in hyps:
            A, B, pairs = _refit(Pz, pid, Qz, A, B, tol_fit, penalty=penalty)
            if len(pairs) < 2:
                continue
            sig = (refl, round(A.real, 2), round(A.imag, 2), round(B.real / 20), round(B.imag / 20))
            if sig in seen:
                continue
            seen.add(sig)
            rms = float(np.sqrt(np.mean([p[2] ** 2 for p in pairs])))
            fits.append(dict(key=(len(pairs), -rms), inliers=len(pairs), rms=rms, scale=float(abs(A)), refl=refl, A=A, B=B, pairs=pairs))
    if not fits:
        return dict(inliers=0, rms=0.0, scale=0.0, refl=False, A=None, B=None, pairs=[], n_hyp=n_hyp_total, nodes_xy=None, extra=0.0)
    fits.sort(key=lambda f: f["key"], reverse=True)
    fits = fits[:n_keep]
    for f in fits:
        f["nodes_xy"] = transformed_nodes(Q, f["A"], f["B"], f["refl"])
        f["extra"] = float(extra_score(f["nodes_xy"])) if extra_score is not None else 0.0
    best = max(fits, key=lambda f: (f["inliers"] + f["extra"], -f["rms"]))
    best["n_hyp"] = n_hyp_total
    if best["refl"] is not None:
        Qxy = np.stack([Q[:, 0], Q[:, 1]], 1)
        ref = _affine_refit(P, pid, Qxy, best["pairs"], tol_fit, penalty)
        if ref is not None and len(ref[1]) > best["inliers"]:
            T, pairs = ref
            best.update(inliers=len(pairs), rms=float(np.sqrt(np.mean([p[2] ** 2 for p in pairs]))), pairs=pairs, nodes_xy=T, affine=True)
            if extra_score is not None:
                best["extra"] = float(extra_score(T))
    return best


def bright_stars(img, n=300, amp_min=10.0):
    """Positions of the n brightest point sources of a sky image (local maxima of a band-passed image)."""
    import cv2
    f = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 2.0)
    hp = f - cv2.GaussianBlur(f, (0, 0), 25.0)
    dil = cv2.dilate(hp, np.ones((15, 15), np.uint8))
    ys, xs = np.nonzero((hp == dil) & (hp > amp_min))
    a = hp[ys, xs]
    o = np.argsort(-a)[:n]
    return np.stack([xs[o], ys[o]], 1).astype(float)


def star_support(T, stars, tol=25.0, size=3000, sat_mask=None):
    """(hits, n_inside): transformed nodes inside the image that sit on a bright star, matched one-to-one.
    Nodes on saturated nebulosity (where no star can be detected) are not counted as observable."""
    inside = (T[:, 0] >= 0) & (T[:, 0] < size) & (T[:, 1] >= 0) & (T[:, 1] < size)
    if sat_mask is not None and inside.any():
        xi = np.clip(T[:, 0].round().astype(int), 0, size - 1); yi = np.clip(T[:, 1].round().astype(int), 0, size - 1)
        inside &= ~sat_mask[yi, xi]
    n_in = int(inside.sum())
    if n_in == 0 or len(stars) == 0:
        return 0, n_in
    d = np.hypot(T[inside, 0][:, None] - stars[None, :, 0], T[inside, 1][:, None] - stars[None, :, 1])
    used_n, used_s, hits = set(), set(), 0
    for idx in np.argsort(d, axis=None):
        a, b = divmod(int(idx), d.shape[1])
        if d[a, b] > tol:
            break
        if a in used_n or b in used_s:
            continue
        used_n.add(a); used_s.add(b); hits += 1
    return hits, n_in


def transformed_nodes(Q, A, B, refl):
    Qz = (Q[:, 0] - 1j * Q[:, 1]) if refl else (Q[:, 0] + 1j * Q[:, 1])
    T = A * Qz + B
    return np.stack([T.real, T.imag], 1)


W_STAR = 0.4          # weight of the bright-star support log-likelihood ratio (patch inliers stay the primary evidence)
STAR_TOL = 25.0
STAR_HIT_RATE = 0.65
STAR_FLOOR = -1.0  # fraction of a true figure's nodes that sit on one of the detected bright stars (train: 0.62-0.85)
SCALE_OK = (2.5, 8.0)  # pattern->image scale of the true figures measured on train/validation: 3.1-6.4
W_SCALE = 2.0         # penalty for fits outside SCALE_OK
W_OUTSIDE = 3.0       # penalty times the fraction of nodes outside the image


HYP_STARS = 40        # brightest stars also used to generate similarity hypotheses


def saturation_mask(img, thr=250, win=21, frac=0.5):
    """True where the neighbourhood is mostly saturated (bright nebulosity): no point source can be detected there."""
    import cv2
    m = cv2.blur((img >= thr).astype(np.float32), (win, win))
    return m > frac


def identify(points, patterns, image_shape=(3000, 3000), dup_flags=None, w_dup=2.0, w_centre=0.0, stars=None, sat_mask=None):
    """points: list of (patch_id, x, y, rank_penalty[, weight]) candidate positions (several per patch allowed).
    dup_flags: {patch_id: True} for patches whose matched star has a near-exact copy in the image (figure-star evidence).
    Returns ranked list of dicts per pattern with 'score' (chance-corrected inliers + priors)."""
    if len(points) < 2:
        return []
    P = np.array([[p[1], p[2]] for p in points], float)
    pid = np.array([p[0] for p in points])
    penalty = np.array([p[3] for p in points], float)
    weight = np.array([p[4] if len(p) > 4 else 1.0 for p in points], float)
    n_patches = len(set(pid))
    n_eff = float(weight.sum())
    area = float((np.ptp(P[:, 0]) + 2 * TOL_FIT) * (np.ptp(P[:, 1]) + 2 * TOL_FIT))
    cx, cy = image_shape[1] / 2.0, image_shape[0] / 2.0
    size = image_shape[0]
    p_star = (len(stars) * np.pi * STAR_TOL ** 2 / float(size * size)) if stars is not None and len(stars) else 0.0

    def support_score(T):
        """Log-likelihood ratio 'figure is here' vs 'chance' of the node/bright-star hits: rewards hits, penalises
        nodes that should be on a bright star but are not, so a complete small figure beats a sparse large one."""
        if stars is None or len(stars) == 0:
            return 0.0
        hits, n_in = star_support(T, stars, STAR_TOL, size, sat_mask)
        q, p = STAR_HIT_RATE, max(p_star, 1e-3)
        llr = hits * np.log(q / p) + (n_in - hits) * np.log((1 - q) / (1 - p))
        return max(W_STAR * llr, STAR_FLOOR)   # the star detector is unreliable in bright nebulae: bounded penalty

    out = []
    for name, Q in patterns.items():
        if len(Q) < 3:
            out.append(dict(name=name, inliers=0, score=-1e9, rms=0.0, scale=0.0, refl=False, pairs=[], nodes=len(Q)))
            continue
        r = fit_pattern(P, pid, Q, penalty=penalty, extra_score=support_score if stars is not None else None,
                        hyp_extra=stars[:HYP_STARS] if stars is not None else None)
        chance = chance_inliers(len(Q), n_eff, area, r["n_hyp"])
        w_inl = float(sum(weight[j] for _, j, _ in r["pairs"]))
        score = w_inl - chance + r.get("extra", 0.0)
        if r["A"] is not None:
            T = r["nodes_xy"]
            outside = float(np.mean((T[:, 0] < 0) | (T[:, 0] >= size) | (T[:, 1] < 0) | (T[:, 1] >= size)))
            score -= W_OUTSIDE * outside
            if r["scale"] < SCALE_OK[0] or r["scale"] > SCALE_OK[1]:
                score -= W_SCALE
        matched_pids = {pid[j] for _, j, _ in r["pairs"]}
        if dup_flags and r["inliers"] >= 4:
            dup_pids = {k for k, v in dup_flags.items() if v}
            score += w_dup * len(dup_pids & matched_pids) - w_dup * len(dup_pids - matched_pids)
        if r["A"] is not None and w_centre:
            T = transformed_nodes(Q, r["A"], r["B"], r["refl"])
            score -= w_centre * np.hypot(T[:, 0].mean() - cx, T[:, 1].mean() - cy) / 1000.0
        out.append(dict(name=name, inliers=r["inliers"], chance=chance, score=score, rms=r["rms"], scale=r["scale"], extra=r.get("extra", 0.0),
                        refl=r["refl"], A=r["A"], B=r["B"], pairs=r["pairs"], nodes=len(Q), matched_pids=matched_pids,
                        nodes_xy=r.get("nodes_xy"), affine=r.get("affine", False),
                        matched_points={pid[j]: (int(P[j, 0]), int(P[j, 1])) for _, j, _ in r["pairs"]}))
    out.sort(key=lambda d: (-d["score"], -d["inliers"], d["rms"]))
    return out
