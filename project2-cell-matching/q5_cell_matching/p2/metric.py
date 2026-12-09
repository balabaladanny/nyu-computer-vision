"""Local re-implementation of the competition metric.

score = 0.5 * (PQ_invivo + PQ_exvivo) / 2 + 0.5 * F1(match_pairs)

PQ per region (IoU > 0.75 => TP; each GT matched once), averaged over regions.
F1 counted over all regions together: a predicted pair is correct iff both
masks are TPs and their matched GT cells form a verified pair.
"""
import json
import numpy as np

from .rle import rles_to_layers

IOU_THR = 0.75


def _contingency(layers_a, na, layers_b, nb):
    """Pixel-overlap matrix (na+1)x(nb+1) between two layered label sets."""
    inter = np.zeros((na + 1, nb + 1), dtype=np.int64)
    for la in layers_a:
        for lb in layers_b:
            idx = la.astype(np.int64) * (nb + 1) + lb.astype(np.int64)
            inter += np.bincount(idx.ravel(), minlength=(na + 1) * (nb + 1)).reshape(na + 1, nb + 1)
    return inter


def match_instances(pred: dict, gt: dict, shape: tuple):
    """Return (tp_pairs {pred_id: gt_id}, ious {pred_id: iou}, n_pred, n_gt)."""
    if len(pred) == 0 or len(gt) == 0:
        return {}, {}, len(pred), len(gt)
    lp, pid = rles_to_layers(pred, shape)
    lg, gid = rles_to_layers(gt, shape)
    npred, ngt = len(pid), len(gid)
    inter = _contingency(lp, npred, lg, ngt)
    area_p = np.array([0] + [sum(int((l == k).sum()) for l in lp) for k in range(1, npred + 1)])
    area_g = np.array([0] + [sum(int((l == k).sum()) for l in lg) for k in range(1, ngt + 1)])
    inter = inter[1:, 1:].astype(np.float64)
    union = area_p[1:, None] + area_g[None, 1:] - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    tp, ious = {}, {}
    used_g = set()
    # IoU > 0.75 pairs are unique by construction; greedy by IoU is exact.
    for i, j in zip(*np.nonzero(iou > IOU_THR)):
        if j in used_g or pid[i] in tp:
            continue
        used_g.add(j)
        tp[pid[i]] = gid[j]
        ious[pid[i]] = float(iou[i, j])
    return tp, ious, npred, ngt


def panoptic_quality(tp_ious: dict, n_pred: int, n_gt: int) -> float:
    ntp = len(tp_ious)
    fp = n_pred - ntp
    fn = n_gt - ntp
    denom = ntp + 0.5 * fp + 0.5 * fn
    if denom == 0:
        return 1.0
    return float(sum(tp_ious.values()) / denom)


def score_region(pred_row: dict, gt_row: dict, shape_iv: tuple, shape_ex: tuple):
    """Score one region. Rows are dicts with keys invivo_instances (dict),
    exvivo_instances (dict), match_pairs (list of [iv, ex])."""
    tp_iv, iou_iv, np_iv, ng_iv = match_instances(pred_row["invivo_instances"], gt_row["invivo_instances"], shape_iv)
    tp_ex, iou_ex, np_ex, ng_ex = match_instances(pred_row["exvivo_instances"], gt_row["exvivo_instances"], shape_ex)
    pq_iv = panoptic_quality(iou_iv, np_iv, ng_iv)
    pq_ex = panoptic_quality(iou_ex, np_ex, ng_ex)
    verified = {(a, b) for a, b in gt_row["match_pairs"]}
    correct = 0
    for iv, ex in pred_row["match_pairs"]:
        if iv in tp_iv and ex in tp_ex and (tp_iv[iv], tp_ex[ex]) in verified:
            correct += 1
    return dict(pq_iv=pq_iv, pq_ex=pq_ex, tp_iv=len(tp_iv), n_pred_iv=np_iv, n_gt_iv=ng_iv,
                tp_ex=len(tp_ex), n_pred_ex=np_ex, n_gt_ex=ng_ex,
                correct_pairs=correct, pred_pairs=len(pred_row["match_pairs"]), verified_pairs=len(verified))


def combine(region_scores: list) -> dict:
    pq_iv = float(np.mean([r["pq_iv"] for r in region_scores]))
    pq_ex = float(np.mean([r["pq_ex"] for r in region_scores]))
    c = sum(r["correct_pairs"] for r in region_scores)
    p = sum(r["pred_pairs"] for r in region_scores)
    v = sum(r["verified_pairs"] for r in region_scores)
    prec = c / p if p else 0.0
    rec = c / v if v else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return dict(pq_iv=pq_iv, pq_ex=pq_ex, precision=prec, recall=rec, f1=f1,
                score=0.5 * (pq_iv + pq_ex) / 2 + 0.5 * f1)


def parse_row(row) -> dict:
    return dict(sample_id=row["sample_id"],
                invivo_instances=json.loads(row["invivo_instances"]) if isinstance(row["invivo_instances"], str) else row["invivo_instances"],
                exvivo_instances=json.loads(row["exvivo_instances"]) if isinstance(row["exvivo_instances"], str) else row["exvivo_instances"],
                match_pairs=json.loads(row["match_pairs"]) if isinstance(row["match_pairs"], str) else row["match_pairs"])
