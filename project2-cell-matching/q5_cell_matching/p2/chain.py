"""Chain propagation of field->ex transforms through strong ex<->ex section links.
T_x = S_yx @ T_y @ Shift(o_x - o_y)   (all in-vivo crops are crops of one field; o = crop offset in the field)."""
import numpy as np


def shift(d):
    return np.array([[1, 0, d[0]], [0, 1, d[1]], [0, 0, 1]], float)


def edge(pairs, y, x):
    """best section transform y->x and its shared-cell count from the pairwise results {(a,b): [cand...]} (a->b)."""
    if (y, x) in pairs and pairs[(y, x)]:
        c = pairs[(y, x)][0]; return np.asarray(c["S"]), c["shared"]
    if (x, y) in pairs and pairs[(x, y)]:
        c = pairs[(x, y)][0]; return np.linalg.inv(np.asarray(c["S"])), c["shared"]
    return None, 0


def chain_propagate(sids, T0, conf, off, pairs, thr, max_rounds=6):
    """Returns {x: dict(T, y, shared, round)} for regions reached from the confident set via links with shared >= thr."""
    known = {s: np.asarray(T0[s]) for s in conf}; out = {}
    for rnd in range(1, max_rounds + 1):
        new = {}
        for x in sids:
            if x in known: continue
            for y, Ty in known.items():
                S, sh = edge(pairs, y, x)
                if S is None or sh < thr: continue
                if x not in new or sh > new[x]["shared"]:
                    new[x] = dict(T=S @ Ty @ shift(np.asarray(off[x], float) - np.asarray(off[y], float)), y=y, shared=sh, round=rnd)
        if not new: break
        for x, v in new.items(): known[x] = v["T"]; out[x] = v
    return out
