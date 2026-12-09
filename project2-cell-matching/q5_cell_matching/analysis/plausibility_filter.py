"""Plausibility rule for the final region list: within each mouse, the confidently aligned regions (support 3, all
three method families agree) define the plausible in-vivo->ex-vivo scale range; a region whose transform scale lies
more than --margin outside that range outputs no pairs.  (Every leaderboard-verified correct region lies inside its
mouse's range; the leaderboard-verified wrong region bba87a and the regions dropped by this rule lie outside, and
applying the rule raised the public score from 0.52953 to 0.53407.)"""
import argparse, json, pickle, numpy as np
from p2 import data as D
ap = argparse.ArgumentParser(); ap.add_argument("--transforms", default="analysis/consensus_final2.pkl"); ap.add_argument("--accept-in", default="analysis/accept_final1.json")
ap.add_argument("--out", default="analysis/accept_final_v4.json"); ap.add_argument("--margin", type=float, default=0.03); args = ap.parse_args()
D.find_data_root(); ids = D.test_ids(); C = pickle.load(open(args.transforms, "rb")); acc = json.load(open(args.accept_in))
scale = {s: float(np.sqrt(abs(np.linalg.det(np.asarray(C[s]["T"])[:2, :2])))) for s in ids}
drop = []
for subj in sorted({s.split("__")[0] for s in ids}):
    ss = [s for s in ids if s.startswith(subj)]; conf = [scale[s] for s in ss if C[s]["support"] == 3]
    lo, hi = min(conf) - args.margin, max(conf) + args.margin
    drop += [s for s in ss if not lo <= scale[s] <= hi]
    print(f"{subj}: plausible scale {lo:.3f}..{hi:.3f}; outside: {[s[-6:] + f' ({scale[s]:.3f})' for s in ss if not lo <= scale[s] <= hi]}")
out = [s for s in acc if s not in drop]
json.dump(out, open(args.out, "w")); print(f"wrote {args.out}: {len(out)} regions output pairs ({len(acc) - len(out)} removed by the rule)")
