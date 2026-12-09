"""Neighbour-section template registration.
All in-vivo images of a subject are crops of one field; adjacent ex-vivo sections share ~half of their paired
in-vivo cells.  For an uncertain region X and a confidently registered region Y, the in-vivo cells paired in Y
(field coordinates) form a sparse, high-precision template for X.  Search X's ex-vivo map over a constrained
(angle, sx, sy) grid with that template, ICP-refine on the template cells, score by the number of template cells
with a mutual ex match (cross-validated) versus chance."""
import numpy as np
from skimage.transform import AffineTransform, estimate_transform
from .joint import surfaces
from .register import mutual_pairs, expected_chance_pairs


def neighbor_search(tmpl_iv, shape_iv, p_ex, ex_map, prior, d_ang=8.0, ang_step=2.0, d_sc=0.06, sc_step=0.03, n_peaks=3, top=12, tol=5.0):
    """tmpl_iv: template in-vivo points (X crop coords). Returns best dict(T, k, chance, z) or None."""
    if len(tmpl_iv) < 5 or len(p_ex) < 5: return None
    th0, sx0, sy0 = prior
    angles = np.arange(th0 - d_ang, th0 + d_ang + 1e-6, ang_step); offs = np.arange(-d_sc, d_sc + 1e-6, sc_step)
    S = surfaces(tmpl_iv, np.ones(len(tmpl_iv)), shape_iv, ex_map, angles=angles, scales=[(sx0 + a, sy0 + b) for a in offs for b in offs], n_peaks=n_peaks)
    peaks = sorted([(sc, T0) for k, (z, pk) in S.items() for sc, T0 in pk], key=lambda x: -x[0])[:top]
    best = None
    for sc, T0 in peaks:
        T = T0
        for t in (12, 8, tol):
            pr, _ = mutual_pairs(T(tmpl_iv), p_ex, t)
            if len(pr) < 4: break
            # similarity-constrained refit keeps a sparse template from shearing onto noise
            T = estimate_transform("similarity", tmpl_iv[pr[:, 0]], p_ex[pr[:, 1]]) if len(pr) < 8 else estimate_transform("affine", tmpl_iv[pr[:, 0]], p_ex[pr[:, 1]])
        pr, _ = mutual_pairs(T(tmpl_iv), p_ex, tol); k = len(pr)
        chance = expected_chance_pairs(len(tmpl_iv), p_ex, T, shape_iv, tol)
        z = (k - chance) / np.sqrt(max(chance, 0.5))
        if best is None or z > best["z"]: best = dict(T=AffineTransform(matrix=T.params), k=k, chance=chance, z=z, n_tmpl=len(tmpl_iv))
    return best
