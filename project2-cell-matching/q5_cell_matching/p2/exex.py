"""Same-modality section-to-section alignment from ex-vivo cell centroids (adjacent sections share ~15-25% of cells).
Global search: rotation x scale grid, FFT cross-correlation of high-passed blob maps at DS=0.25 (full overlap range),
then ICP (mutual NN) refinement with a similarity transform; score = shared cells vs chance."""
import numpy as np, cv2
from scipy.signal import fftconvolve
from skimage.transform import SimilarityTransform, estimate_transform
from .register import mutual_pairs

DSX = 0.25; SIG = 1.2


def _blob(pts, shape):
    H, W = int(np.ceil(shape[0] * DSX)), int(np.ceil(shape[1] * DSX)); m = np.zeros((H, W), np.float32)
    ix = np.clip(np.round(pts[:, 0] * DSX).astype(int), 0, W - 1); iy = np.clip(np.round(pts[:, 1] * DSX).astype(int), 0, H - 1)
    np.add.at(m, (iy, ix), 1.0); m = cv2.GaussianBlur(m, (0, 0), SIG); return m - cv2.GaussianBlur(m, (0, 0), 10)


def _icp(S, pa, pb, tols=(15, 10, 7, 5)):
    for t in tols:
        pr, _ = mutual_pairs(S(pa), pb, t)
        if len(pr) < 6: break
        S = estimate_transform("similarity", pa[pr[:, 0]], pb[pr[:, 1]])
    pr, d = mutual_pairs(S(pa), pb, tols[-1]); return S, pr


def _chance(S, pa, pb, shape_b, tol=5.0):
    q = S(pa); H, W = shape_b; inside = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
    return inside.sum() * len(pb) / (H * W) * np.pi * tol ** 2, int(inside.sum())


def ex_ex_align(pa, shape_a, pb, shape_b, angles=np.arange(-36, 37, 2.0), scales=(0.95, 1.0, 1.05), n_peaks=3, top=10):
    """Returns list of candidates sorted by z: dict(S 3x3 (a->b), shared, chance, z, n_inside)."""
    if len(pa) < 10 or len(pb) < 10: return []
    B = _blob(pb, shape_b); ca = np.array([shape_a[1] / 2, shape_a[0] / 2])
    peaks = []
    for s in scales:
        for a in angles:
            th = np.deg2rad(a); R = s * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            q = (pa - ca) @ R.T                                  # rotated about A's centre
            off = q.min(0) - 8; qa = q - off                        # template coordinates (full res)
            tshape = (int(np.ceil(qa[:, 1].max() + 8)), int(np.ceil(qa[:, 0].max() + 8)))
            Tm = _blob(qa, tshape)
            cc = fftconvolve(B, Tm[::-1, ::-1], mode="full")       # correlation; index (y, x) -> shift
            r = cc.copy()
            for _ in range(n_peaks):
                py, px = np.unravel_index(r.argmax(), r.shape); v = float(r[py, px])
                # template top-left at (px - Tw + 1, py - Th + 1) in B (DS coords)
                tx = (px - Tm.shape[1] + 1) / DSX; ty = (py - Tm.shape[0] + 1) / DSX
                t = np.array([tx, ty]) + off - R @ ca               # b = R (a - ca) - off + shift  => b = R a + (shift + ... )
                t = np.array([tx, ty]) - off * 0 + (-off) * 0       # placeholder (overwritten below)
                shift = np.array([tx, ty])                          # b = R(a - ca) - off + shift
                M = np.eye(3); M[:2, :2] = R; M[:2, 2] = shift - off - R @ ca
                peaks.append((v, M))
                r[max(0, py - 6):py + 7, max(0, px - 6):px + 7] = -np.inf
    peaks.sort(key=lambda x: -x[0]); out = []; seen = []
    for v, M in peaks:
        if len(out) >= top: break
        if any(np.linalg.norm(M[:2, 2] - s_[:2, 2]) < 20 and abs(np.degrees(np.arctan2(M[1, 0], M[0, 0]) - np.arctan2(s_[1, 0], s_[0, 0]))) < 3 for s_ in seen): continue
        seen.append(M)
        S, pr = _icp(SimilarityTransform(matrix=M), pa, pb)
        ch, n_in = _chance(S, pa, pb, shape_b)
        out.append(dict(S=S.params, shared=len(pr), chance=ch, z=(len(pr) - ch) / np.sqrt(max(ch, 0.5)), n_inside=n_in))
    out.sort(key=lambda c: -c["z"]); return out
