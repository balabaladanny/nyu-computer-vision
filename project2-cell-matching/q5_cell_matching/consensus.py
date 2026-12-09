"""Consensus over cached registration methods.  python consensus.py --methods A,B,C,D --out analysis/consensus_X.pkl [--agree-px 30]"""
import argparse, pickle, numpy as np, pandas as pd
from p2 import data as D
ap = argparse.ArgumentParser(); ap.add_argument("--methods", required=True); ap.add_argument("--out", required=True); ap.add_argument("--agree-px", type=float, default=30.0)
ap.add_argument("--prefer", default="", help="representative preference order, e.g. C,D")
args = ap.parse_args(); D.find_data_root(); names = args.methods.split(",")
M = {n: pickle.load(open(f"analysis/methods/{n}.pkl", "rb")) for n in names}; pref = [p for p in args.prefer.split(",") if p]
out, rows = {}, []
for sid in D.test_ids():
    iv = D.load_pair(D.region_dir(D.TEST_DIR, sid))[0]; H, W = iv.shape
    c = np.c_[np.array([[0, 0], [W, 0], [W, H], [0, H], [W / 2, H / 2]], float), np.ones(5)]
    Ts = {n: M[n][sid]["T"] for n in names if M[n][sid]["T"] is not None}; best = None
    for n, T in Ts.items():
        mem = [k for k, U in Ts.items() if np.linalg.norm((c @ T.T)[:, :2] - (c @ U.T)[:, :2], axis=1).mean() < args.agree_px]
        key = (len(mem), sum(M[k][sid]["conf"] for k in mem))
        if best is None or key > best[0]: best = (key, n, mem)
    if best is None: out[sid] = dict(T=None, support=0, members=""); continue
    (sup, _), n, mem = best
    rep = next((p for p in pref if p in mem), n)
    out[sid] = dict(T=Ts[rep], support=sup, members="+".join(sorted(mem)), rep=rep)
    rows.append(dict(sid=sid[8:], support=sup, members="+".join(sorted(mem)), rep=rep, **{f"c_{k}": round(M[k][sid]["conf"], 1) for k in names}))
pickle.dump(out, open(args.out, "wb")); d = pd.DataFrame(rows); pd.set_option("display.width", 220)
print(d.to_string()); print("support counts:", d.support.value_counts().sort_index().to_dict())
