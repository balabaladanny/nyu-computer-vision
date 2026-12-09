"""In-vivo -> ex-vivo registration from detected cell centroids.

Coarse: brute-force similarity search (angle x scale) by cross-correlating Gaussian
blob maps of the two centroid sets (density-normalised ex-vivo map, half resolution).
Fine: ICP-style affine refinement on mutual nearest neighbours with shrinking tolerance.
"""
import numpy as np, cv2
from scipy.spatial import cKDTree
from skimage.transform import estimate_transform, AffineTransform


def blob_map(pts, shape, sigma, ds):
    H, W = max(1, int(np.ceil(shape[0] * ds))), max(1, int(np.ceil(shape[1] * ds)))
    m = np.zeros((H, W), np.float32)
    if len(pts):
        ix = np.clip(np.round(pts[:, 0] * ds).astype(int), 0, W - 1)
        iy = np.clip(np.round(pts[:, 1] * ds).astype(int), 0, H - 1)
        np.add.at(m, (iy, ix), 1.0)
    return cv2.GaussianBlur(m, (0, 0), max(0.5, sigma * ds))


def coarse_search(pts_iv, shape_iv, pts_ex, shape_ex, angles=None, scales=None, ds=0.5, sigma=4.0, topk=6, norm_sigma=40.0):
    """Return list of (score, AffineTransform iv->ex) for the top-k correlation peaks."""
    angles = np.arange(-30, 31, 2) if angles is None else angles
    scales = np.arange(0.85, 1.101, 0.05) if scales is None else scales
    ex_map = blob_map(pts_ex, shape_ex, sigma, ds)
    ex_norm = ex_map - cv2.GaussianBlur(ex_map, (0, 0), norm_sigma * ds)
    cands = []
    margin = 3 * sigma
    for s in scales:
        for a in angles:
            th = np.deg2rad(a)
            A = s * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            q = pts_iv @ A.T
            corners = np.array([[0, 0], [shape_iv[1], 0], [shape_iv[1], shape_iv[0]], [0, shape_iv[0]]], float) @ A.T
            bmin = corners.min(0) - margin
            bmax = corners.max(0) + margin
            tshape = (int(np.ceil((bmax[1] - bmin[1]))), int(np.ceil((bmax[0] - bmin[0]))))
            tmpl = blob_map(q - bmin, tshape, sigma, ds)
            if tmpl.shape[0] >= ex_norm.shape[0] or tmpl.shape[1] >= ex_norm.shape[1]:
                continue
            res = cv2.matchTemplate(ex_norm, tmpl, cv2.TM_CCORR)
            # a few best peaks per (a, s): take global max and suppress
            flat = res.ravel()
            idx = np.argpartition(flat, -3)[-3:]
            for i in idx:
                py, px = np.unravel_index(i, res.shape)
                t = np.array([px, py]) / ds - bmin
                T = AffineTransform(matrix=np.array([[A[0, 0], A[0, 1], t[0]], [A[1, 0], A[1, 1], t[1]], [0, 0, 1]]))
                cands.append((float(flat[i]), T))
    cands.sort(key=lambda c: -c[0])
    # non-maximum suppression on translation (keep diverse candidates)
    kept = []
    for sc, T in cands:
        if all(np.linalg.norm(T.params[:2, 2] - K.params[:2, 2]) > 25 for _, K in kept):
            kept.append((sc, T))
        if len(kept) >= topk:
            break
    return kept


def mutual_pairs(q, pts_ex, tol):
    """Mutual nearest neighbours between transformed iv points q and ex points within tol."""
    if len(q) == 0 or len(pts_ex) == 0:
        return np.zeros((0, 2), int), np.zeros(0)
    t_ex = cKDTree(pts_ex); t_q = cKDTree(q)
    d, j = t_ex.query(q, k=1)
    d2, i2 = t_q.query(pts_ex, k=1)
    pairs = [(i, j[i]) for i in range(len(q)) if d[i] < tol and i2[j[i]] == i]
    pairs = np.array(pairs, int).reshape(-1, 2)
    return pairs, d[pairs[:, 0]] if len(pairs) else np.zeros(0)


def refine(T, pts_iv, pts_ex, tols=(15, 10, 7, 5), min_pairs=6):
    for tol in tols:
        q = T(pts_iv)
        pairs, _ = mutual_pairs(q, pts_ex, tol)
        if len(pairs) < min_pairs:
            break
        T = estimate_transform("affine", pts_iv[pairs[:, 0]], pts_ex[pairs[:, 1]])
    q = T(pts_iv)
    pairs, d = mutual_pairs(q, pts_ex, tols[-1])
    return T, pairs, d


def expected_chance_pairs(n_iv, pts_ex, T, shape_iv, tol):
    """Expected number of random coincidences: ex density inside the mapped FOV * n_iv * pi tol^2."""
    import matplotlib.path as mpath
    corners = T(np.array([[0, 0], [shape_iv[1], 0], [shape_iv[1], shape_iv[0]], [0, shape_iv[0]]], float))
    area = 0.5 * abs(np.dot(corners[:, 0], np.roll(corners[:, 1], 1)) - np.dot(corners[:, 1], np.roll(corners[:, 0], 1)))
    inside = mpath.Path(corners).contains_points(pts_ex).sum() if len(pts_ex) else 0
    dens = inside / max(area, 1.0)
    return n_iv * dens * np.pi * tol ** 2


def register(pts_iv, shape_iv, pts_ex, shape_ex, tol=5.0, **kw):
    """Full pipeline. Returns dict(T, pairs, dists, n_pairs, chance, score, ok)."""
    pts_iv = np.asarray(pts_iv, float).reshape(-1, 2); pts_ex = np.asarray(pts_ex, float).reshape(-1, 2)
    if len(pts_iv) < 6 or len(pts_ex) < 6:
        return dict(T=None, pairs=np.zeros((0, 2), int), dists=np.zeros(0), n_pairs=0, chance=0, score=0, ok=False)
    best = None
    for sc, T0 in coarse_search(pts_iv, shape_iv, pts_ex, shape_ex, **kw):
        T, pairs, d = refine(T0, pts_iv, pts_ex, tols=(15, 10, 7, tol))
        if best is None or len(pairs) > best["n_pairs"]:
            best = dict(T=T, pairs=pairs, dists=d, n_pairs=len(pairs), coarse=sc)
    chance = expected_chance_pairs(len(pts_iv), pts_ex, best["T"], shape_iv, tol)
    best["chance"] = chance
    best["score"] = best["n_pairs"] / max(chance, 1e-6)
    best["ok"] = best["n_pairs"] >= max(8, 3 * chance)
    return best
