"""Iterative candidate selection: static candidates (neighbour-template) + chain links recomputed from the current
transforms of the other regions; a region's transform is replaced when a candidate's ncv beats the current by >= margin."""
import numpy as np
from .chain import edge, shift


def select_iter(ids, base, sup, nb_cands, pairs, off, ncv_fn, margin=2, sh_min=15, max_rounds=4, max_support=2, min_ncv=0, refine_fn=None, order=None):
    T = {s: np.asarray(base[s]) for s in ids}; cur = {s: ncv_fn(s, T[s]) for s in ids}; log = []
    for rnd in range(1, max_rounds + 1):
        changed = []
        for x in (order(T) if order else ids):
            if sup[x] > max_support: continue
            pool = [("nb", np.asarray(c)) for c in nb_cands.get(x, [])]
            for y in ids:
                if y == x or y.split("__")[0] != x.split("__")[0]: continue
                Sm, sh = edge(pairs, y, x)
                if Sm is not None and sh >= sh_min: pool.append((f"chain:{y[-6:]}", Sm @ T[y] @ shift(np.asarray(off[x], float) - np.asarray(off[y], float))))
            if not pool: continue
            if refine_fn is not None: pool = pool + [(k + '+icp', refine_fn(x, M)) for k, M in pool]
            scored = [(k, M, ncv_fn(x, M)) for k, M in pool]; k, M, nv = max(scored, key=lambda c: c[2])
            if nv >= cur[x] + margin and nv > cur[x] and nv >= min_ncv:
                T[x] = M; log.append((rnd, x, k, cur[x], nv)); cur[x] = nv; changed.append(x)
        if not changed: break
    return T, log
