"""Constrained re-registration: search only near a subject-level prior (rotation, x/y scale) taken from the
subject's confident regions; finer grid than the global search; candidates refined by ICP and scored by ncv."""
import numpy as np
from .joint import surfaces, _candidate


def params_of(M):
    A = np.asarray(M)[:2, :2]
    return np.degrees(np.arctan2(A[1, 0], A[0, 0])), np.hypot(A[0, 0], A[1, 0]), np.hypot(A[0, 1], A[1, 1])


def prior_from(Ms):
    return np.median(np.array([params_of(M) for M in Ms]), axis=0)


def corner_dist(T1, T2, shape_iv):
    H, W = shape_iv; c = np.c_[np.array([[0, 0], [W, 0], [W, H], [0, H], [W / 2, H / 2]], float), np.ones(5)]
    return float(np.linalg.norm((c @ np.asarray(T1).T)[:, :2] - (c @ np.asarray(T2).T)[:, :2], axis=1).mean())


def constrained_search(r, ex_map, prior, d_ang=8.0, ang_step=1.0, d_sc=0.06, sc_step=0.03, n_peaks=3, top=15, tol=5.0,
                       keep_ang=10.0, keep_sc=0.08):
    th0, sx0, sy0 = prior
    angles = np.arange(th0 - d_ang, th0 + d_ang + 1e-6, ang_step)
    offs = np.arange(-d_sc, d_sc + 1e-6, sc_step)
    S = surfaces(r["p_iv"], r["w_iv"], r["shape_iv"], ex_map, angles=angles, scales=[(sx0 + a, sy0 + b) for a in offs for b in offs], n_peaks=n_peaks)
    peaks = sorted([(sc, T0) for k, (z, pk) in S.items() for sc, T0 in pk], key=lambda x: -x[0])
    cands, seen = [], []
    for sc, T0 in peaks:
        t0 = T0.params[:2, 2]
        if any(np.linalg.norm(t0 - q) < 6 for q in seen): continue
        seen.append(t0)
        c = _candidate(T0, r, "ncv", tol)
        th, sx, sy = params_of(c["T"].params)
        if abs(((th - th0) + 180) % 360 - 180) <= keep_ang and abs(sx - sx0) <= keep_sc and abs(sy - sy0) <= keep_sc:
            cands.append(c)
        if len(seen) >= top: break
    if not cands: return None
    cands.sort(key=lambda c: -c["ncv"]); best = cands[0]
    second = max([c["ncv"] for c in cands[1:] if corner_dist(c["T"].params, best["T"].params, r["shape_iv"]) > 30], default=0)
    return dict(T=best["T"].params, ncv=best["ncv"], n=best["n"], margin=best["ncv"] - second)
