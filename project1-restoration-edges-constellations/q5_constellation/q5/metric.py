"""Local re-implementation of the competition metric."""
import numpy as np


def ramp(d, full=12.0, zero=36.0):
    if d <= full:
        return 1.0
    if d >= zero:
        return 0.0
    return 1.0 - (d - full) / (zero - full)


def f1(tp, fp, fn):
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def score_scene(gt, gt_name, pred, pred_name):
    """gt/pred: dict k -> None | (x, y, m). Returns dict of the 4 components and total."""
    ks = sorted(gt)
    tp = sum(1 for k in ks if gt[k] is not None and pred.get(k) is not None)
    fp = sum(1 for k in ks if gt[k] is None and pred.get(k) is not None)
    fn = sum(1 for k in ks if gt[k] is not None and pred.get(k) is None)
    tn = sum(1 for k in ks if gt[k] is None and pred.get(k) is None)
    presence = 0.5 * (f1(tp, fp, fn) + f1(tn, fn, fp))
    present_ks = [k for k in ks if gt[k] is not None]
    loc = np.mean([ramp(np.hypot(pred[k][0] - gt[k][0], pred[k][1] - gt[k][1])) if pred.get(k) is not None else 0.0
                   for k in present_ks]) if present_ks else 0.0
    fig = [np.array(gt[k][:2], float) for k in ks if gt[k] is not None and gt[k][2] == 1]
    rep = [np.array(pred[k][:2], float) for k in ks if pred.get(k) is not None]
    geo = 0.0
    if fig:
        if rep:
            D = np.array([[np.hypot(*(f - r)) for r in rep] for f in fig])
            used_f, used_r, total = set(), set(), 0.0
            for idx in np.argsort(D, axis=None):
                i, j = divmod(int(idx), D.shape[1])
                if i in used_f or j in used_r:
                    continue
                used_f.add(i); used_r.add(j); total += ramp(D[i, j])
                if len(used_f) == len(fig) or len(used_r) == len(rep):
                    break
            geo = total / len(fig)
    ident = 1.0 if pred_name == gt_name else 0.0
    total = 0.25 * presence + 0.20 * loc + 0.25 * geo + 0.30 * ident
    return dict(presence=presence, localization=loc, geometric=geo, identification=ident, total=total,
                tp=tp, fp=fp, fn=fn, tn=tn)
