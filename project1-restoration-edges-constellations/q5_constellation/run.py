"""End-to-end Q5 pipeline: localise every query patch, decide presence, name the constellation, write the submission.

Usage:
    python run.py --data ../participant --out submission.csv            # all validation scenes
    python run.py --data ../participant --scenes constellation_01        # subset
Intermediate per-patch candidates are cached in --cache so the decision stage can be re-run cheaply.
"""
import argparse, os, sys, time
from q5.data import list_scenes, write_submission, parse_gt, load_gray
from q5.patterns import load_patterns
from q5.pipeline import localize_scene
from q5.decide import decide_scene, scene_threshold
from q5.metric import score_scene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../participant")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--split", default="validation", choices=["validation", "train", "all"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--thr", type=float, default=None)
    ap.add_argument("--thr_cand", type=float, default=None)
    ap.add_argument("--w_dup", type=float, default=2.0)
    a = ap.parse_args()
    patterns = load_patterns(os.path.join(a.data, "patterns"))
    scenes = [s for s in list_scenes(a.data) if (a.split == "all" or s["split"] == a.split) and (a.scenes is None or s["id"] in a.scenes)]
    gt_path = os.path.join(a.data, "train_ground_truth.csv")
    gt = parse_gt(gt_path) if os.path.exists(gt_path) else {}
    results, scores = {}, []
    t0 = time.time()
    for s in scenes:
        cands = localize_scene(s, a.cache, workers=a.workers, log=lambda m: print(m, flush=True))
        pred, name, ranking = decide_scene(cands, patterns, thr_present=a.thr, thr_cand=a.thr_cand, w_dup=a.w_dup, return_ranking=True, image=load_gray(s["image"]))
        results[s["id"]] = (pred, name)
        n_present = sum(1 for v in pred.values() if v is not None)
        thr_used, nq = scene_threshold(cands) if a.thr is None else (a.thr, float("nan"))
        top = [(r["name"], r["inliers"], round(r["score"], 1)) for r in ranking[:3]]
        line = f"{s['id']}: present={n_present}/{len(pred)} thr={thr_used:.2f} name={name} top3={top}"
        if s["id"] in gt:
            sc = score_scene(gt[s["id"]][0], gt[s["id"]][1], pred, name); scores.append(sc["total"])
            line += f"  | local score={sc['total']:.3f}"
        print(line, flush=True)
    sample = os.path.join(a.data, "sample_submission.csv")
    if a.split != "train" and os.path.exists(sample):
        write_submission(sample, results, a.out)
        print(f"wrote {a.out}")
    if scores:
        print(f"mean local score: {sum(scores) / len(scores):.4f}")
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
