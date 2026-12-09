"""Diagnostics of the identification stage on cached scenes: top patterns with inliers, chance, duplicate prior terms."""
import sys, pickle, numpy as np
from q5.patterns import load_patterns
from q5.decide import decide_scene, scene_threshold, choose_candidates
from q5.data import list_scenes, load_gray
scenes = {s['id']: s for s in list_scenes('../participant')}
pats = load_patterns('../participant/patterns')
for sid in sys.argv[1:]:
    cands = pickle.load(open(f'cache/{sid}.pkl', 'rb'))
    thr, nq = scene_threshold(cands)
    pred, name, ranking = decide_scene(cands, pats, return_ranking=True, image=load_gray(scenes[sid]['image']))
    present = [k for k, c in cands.items() if c and c[0]['rms2'] <= thr]
    dup = [k for k in present if any(c.get('n_dup', 0) > 0 for c in choose_candidates(cands[k], thr + 1.2))]
    border = [k for k, c in cands.items() if c and thr < c[0]['rms2'] <= thr * 1.3]
    print(f"\n{sid}: thr={thr:.2f} present={len(present)}/{len(cands)} dup_patches={dup} borderline={len(border)}")
    for r in ranking[:5]:
        dm = len(set(dup) & r['matched_pids']); du = len(set(dup) - r['matched_pids'])
        cx, cy = (r['nodes_xy'].mean(0) if r.get('nodes_xy') is not None else (np.nan, np.nan))
        print(f"   {r['name']:16s} inl={r['inliers']:2d} chance={r.get('chance', 0):.0f} dup(m/u)={dm}/{du} star={r.get('extra', 0):4.1f} score={r['score']:5.1f} rms={r['rms']:4.1f} scale={r['scale']:4.2f} affine={r.get('affine', False)} matched={sorted(r['matched_pids'])}")
