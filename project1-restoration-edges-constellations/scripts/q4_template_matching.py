# -*- coding: utf-8 -*-
"""
CS-GY 6643 Project 1 - Q4: Template Matching in a Large Panorama

Pipeline
  1. Load the 6000x3000 panorama and the five queries; wrap the panorama
     horizontally (append the first 179 columns) so that regions crossing the
     seam can be matched like any other region.
  2. Diagnose the transformation of every query with SIFT + RANSAC (affine):
     anisotropic scale, rotation, shear, and the photometric change between the
     query and its candidate region.
  3. Bring every query to the canonical 180x180 geometry (the original region
     size is known), band-pass filter query and panorama, then run normalised
     cross-correlation (per channel, averaged) over the whole wrapped panorama.
  4. Decide presence from the correlation peak and its uniqueness (2nd best /
     best), with thresholds calibrated on negative controls (flipped / rotated
     versions of the same queries, which are certainly not in the panorama),
     corroborated by the independent SIFT localisation.
  5. Report the top-left corner of the 180x180 region (x in [0,6000), y in
     [0,2820]), draw the annotated panorama (boxes split at the seam), and
     save the coordinate table.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2

# ----------------------------------------------------------------------
# 0. Paths
# ----------------------------------------------------------------------
Q4_DIR = os.environ.get("PIC_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "picture_files"))
Q4_OUT = os.environ.get("Q4_OUT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "q4"))
TEMPLATE_DIR = os.environ.get("Q4_TEMPLATES", "")
os.makedirs(Q4_OUT, exist_ok=True)
PANO_PATH = os.path.join(Q4_DIR, "search_scene.jpg")
QUERY_IDS = [f"query_{i:02d}" for i in range(1, 6)]


def find_query(qid):
    cands = [os.path.join(TEMPLATE_DIR, qid + ".png")] if TEMPLATE_DIR else []
    cands += [os.path.join(Q4_DIR, "templates", qid + ".png"), os.path.join(Q4_DIR, qid + ".png")]
    for c in cands:
        if os.path.exists(c):
            return c
    raise FileNotFoundError(f"{qid}.png not found in {cands}")


REGION = 180                      # the original region is 180x180
PW, PH = 6000, 3000

# ----------------------------------------------------------------------
# 1. Load panorama (wrapped) and queries
# ----------------------------------------------------------------------
pano = cv2.imread(PANO_PATH, cv2.IMREAD_COLOR)                 # BGR
assert pano.shape[:2] == (PH, PW), pano.shape
pano_w = np.concatenate([pano, pano[:, :REGION - 1]], axis=1)  # width 6179: top-left x in [0, 5999] covers seam-crossing regions
gray_w = cv2.cvtColor(pano_w, cv2.COLOR_BGR2GRAY)
print(f"panorama {PW}x{PH}, wrapped width {pano_w.shape[1]}")

queries = {}
for qid in QUERY_IDS:
    q = cv2.imread(find_query(qid), cv2.IMREAD_UNCHANGED)
    if q.ndim == 3 and q.shape[2] == 4:
        q = cv2.cvtColor(q, cv2.COLOR_BGRA2BGR)
    queries[qid] = q
    print(f"{qid}: {q.shape[1]}x{q.shape[0]}  (aspect ratio {q.shape[1] / q.shape[0]:.3f}, "
          f"implied scale from 180x180: sx={q.shape[1] / REGION:.3f}, sy={q.shape[0] / REGION:.3f})")

fig, ax = plt.subplots(1, 5, figsize=(18, 4))
for a, qid in zip(ax, QUERY_IDS):
    a.imshow(cv2.cvtColor(queries[qid], cv2.COLOR_BGR2RGB)); a.set_title(f"{qid}  {queries[qid].shape[1]}x{queries[qid].shape[0]}"); a.axis("off")
plt.tight_layout(); plt.savefig(os.path.join(Q4_OUT, "fig_queries.png"), dpi=110); plt.show()


# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
def decompose_affine(M):
    """2x2 linear part -> scale_x, scale_y, rotation (deg), shear (deg)."""
    a, b, c, d = M[0, 0], M[0, 1], M[1, 0], M[1, 1]
    sx = np.hypot(a, c); theta = np.degrees(np.arctan2(c, a))
    # remove rotation, then read scale_y and shear
    ct, st = np.cos(np.radians(theta)), np.sin(np.radians(theta))
    R_inv = np.array([[ct, st], [-st, ct]])
    S = R_inv @ M
    sy = S[1, 1]; shear = np.degrees(np.arctan2(S[0, 1], S[1, 1]))
    return sx, sy, theta, shear


def bandpass(img, s1=1.0, s2=4.0):
    """Difference-of-Gaussians band-pass (per channel): keeps star / dust-lane structure, removes smooth
    brightness gradients and large blobs that produce high but meaningless correlations."""
    f = img.astype(np.float32)
    out = np.empty_like(f)
    for c in range(f.shape[2]):
        out[..., c] = cv2.GaussianBlur(f[..., c], (0, 0), s1) - cv2.GaussianBlur(f[..., c], (0, 0), s2)
    return out


def ncc_map(patch, pano_img):
    """Mean over channels of the normalised cross-correlation (TM_CCOEFF_NORMED) map."""
    acc = None
    for c in range(3):
        m = cv2.matchTemplate(np.ascontiguousarray(pano_img[..., c], dtype=np.float32),
                              np.ascontiguousarray(patch[..., c], dtype=np.float32), cv2.TM_CCOEFF_NORMED)
        acc = m if acc is None else acc + m
    return acc / 3.0


def peak_stats(score):
    """Best peak, its integer location, sub-pixel refinement (parabolic), and the best peak >= 180 px away."""
    y, x = np.unravel_index(np.argmax(score), score.shape)
    peak = float(score[y, x])
    def refine(fm, f0, fp):
        d = fm - 2 * f0 + fp
        return float(np.clip(0.5 * (fm - fp) / d, -0.5, 0.5)) if d < 0 else 0.0
    dx = refine(score[y, x - 1], score[y, x], score[y, x + 1]) if 0 < x < score.shape[1] - 1 else 0.0
    dy = refine(score[y - 1, x], score[y, x], score[y + 1, x]) if 0 < y < score.shape[0] - 1 else 0.0
    s = score.copy(); s[max(0, y - REGION):y + REGION + 1, max(0, x - REGION):x + REGION + 1] = -np.inf
    second = float(s.max())
    return {"peak": peak, "x": int(x), "y": int(y), "x_sub": x + dx, "y_sub": y + dy, "second": second, "ratio": second / max(peak, 1e-9)}


def canonical_patch(q, geom=None):
    """
    Undo the query's transformation and return the 180x180 patch in panorama geometry.
    geom = (sx, sy, theta) estimated by SIFT; when the rotation is negligible the
    query is simply resized to 180x180 (the original size is known), otherwise it
    is rotated back first.
    """
    if geom is not None and abs(geom[2]) > 2.0:
        h, w = q.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), geom[2], 1.0)       # rotate by +theta to undo -theta? sign handled below
        # the affine maps query -> panorama with rotation theta; undo it by rotating the query by -theta... but
        # cv2 uses counter-clockwise positive angles in image coordinates (y down): pass theta directly.
        cos, sin = abs(M[0, 0]), abs(M[0, 1])
        nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
        M[0, 2] += nw / 2 - w / 2; M[1, 2] += nh / 2 - h / 2
        q = cv2.warpAffine(q, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        # crop the central region that corresponds to the unrotated square
        side_w, side_h = int(round(REGION * geom[0])), int(round(REGION * geom[1]))
        cy, cx = nh // 2, nw // 2
        q = q[max(0, cy - side_h // 2):cy - side_h // 2 + side_h, max(0, cx - side_w // 2):cx - side_w // 2 + side_w]
    return cv2.resize(q, (REGION, REGION), interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------------
# 2. Transformation diagnosis: SIFT + RANSAC (affine) per query
# ----------------------------------------------------------------------
sift = cv2.SIFT_create(contrastThreshold=0.02)
kp_p, des_p = sift.detectAndCompute(gray_w, None)
print(f"\nSIFT keypoints in the wrapped panorama: {len(kp_p)}")
bf = cv2.BFMatcher(cv2.NORM_L2)

sift_res = {}
for qid in QUERY_IDS:
    q = queries[qid]
    kq, dq = sift.detectAndCompute(cv2.cvtColor(q, cv2.COLOR_BGR2GRAY), None)
    good = []
    if dq is not None and len(kq) >= 2:
        for pair in bf.knnMatch(dq, des_p, k=2):
            if len(pair) == 2 and pair[0].distance < 0.8 * pair[1].distance:
                good.append(pair[0])
    res = {"keypoints": len(kq), "good_matches": len(good), "inliers": 0}
    if len(good) >= 4:
        src = np.float32([kq[m.queryIdx].pt for m in good]); dst = np.float32([kp_p[m.trainIdx].pt for m in good])
        A, inl = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=10000, confidence=0.999)
        if A is not None and inl is not None and inl.sum() >= 6:
            sx, sy, th, sh = decompose_affine(A[:, :2])
            h, w = q.shape[:2]
            corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]) @ A[:, :2].T + A[:, 2]
            res.update({"inliers": int(inl.sum()), "scale_x": sx, "scale_y": sy, "rotation_deg": th, "shear_deg": sh,
                        "top_left": (float(corners[0, 0]), float(corners[0, 1])),
                        "region_w": float(np.linalg.norm(corners[1] - corners[0])), "region_h": float(np.linalg.norm(corners[3] - corners[0]))})
    sift_res[qid] = res

rows = []
for qid, r in sift_res.items():
    rows.append({"query": qid, "SIFT kp": r["keypoints"], "ratio-test matches": r["good_matches"], "RANSAC inliers": r["inliers"],
                 "scale_x": round(r.get("scale_x", np.nan), 3), "scale_y": round(r.get("scale_y", np.nan), 3),
                 "rotation (deg)": round(r.get("rotation_deg", np.nan), 2), "shear (deg)": round(r.get("shear_deg", np.nan), 2),
                 "region size (px)": (round(r.get("region_w", np.nan), 1), round(r.get("region_h", np.nan), 1)),
                 "SIFT top-left": tuple(round(v, 1) for v in r.get("top_left", (np.nan, np.nan)))})
print("\n=== Geometric diagnosis (query -> panorama affine estimated by SIFT + RANSAC) ===")
print(pd.DataFrame(rows).to_string(index=False))

# ----------------------------------------------------------------------
# 3. Canonical 180x180 patch + full-panorama NCC search (band-passed)
# ----------------------------------------------------------------------
# NCC is invariant to a per-channel gain/offset, but on raw intensities a smooth bright
# region correlates well with *any* smooth template.  Both panorama and patch are therefore
# band-pass filtered first: only star / dust structure is compared.  Raw NCC is kept for
# comparison in the tables.
pano_bp = bandpass(pano_w)
VARIANTS = {"identity": lambda p: p, "flip_lr": lambda p: p[:, ::-1], "flip_ud": lambda p: p[::-1],
            "rot90": lambda p: np.rot90(p, 1), "rot180": lambda p: np.rot90(p, 2), "rot270": lambda p: np.rot90(p, 3)}

match = {}
for qid in QUERY_IDS:
    r = sift_res[qid]
    geom = (r["scale_x"], r["scale_y"], r["rotation_deg"]) if r["inliers"] >= 6 else None
    patch = canonical_patch(queries[qid], geom)
    patch_bp = bandpass(patch)
    scores = {}
    for vname, f in VARIANTS.items():
        st = peak_stats(ncc_map(f(patch_bp), pano_bp))
        scores[vname] = st
        if vname == "identity":
            score_id = ncc_map(patch_bp, pano_bp)
            raw = peak_stats(ncc_map(f(patch), pano_w))
    match[qid] = {"patch": patch, "scores": scores, "score_map": score_id, "raw": raw}

# ----------------------------------------------------------------------
# 4. Presence decision calibrated with negative controls
# ----------------------------------------------------------------------
# The flipped / rotated variants of every query are certainly not in the panorama, so their
# best peak and their uniqueness ratio (2nd best / best) sample the "absent" behaviour for
# these very images.  A present query must have a peak far above every negative control AND
# a clearly unique peak.
null_peak = np.array([v["peak"] for qid in QUERY_IDS for k, v in match[qid]["scores"].items() if k != "identity"])
null_ratio = np.array([v["ratio"] for qid in QUERY_IDS for k, v in match[qid]["scores"].items() if k != "identity"])
T_PEAK = max(0.35, 2.0 * null_peak.max())      # at least twice the strongest negative control
T_RATIO = 0.5                                   # 2nd-best peak must be below half of the best
print(f"\nnegative controls (n={len(null_peak)}): band-pass NCC peak max={null_peak.max():.3f} mean={null_peak.mean():.3f}; "
      f"uniqueness ratio min={null_ratio.min():.2f} mean={null_ratio.mean():.2f}")
print(f"decision rule: present  <=>  peak >= {T_PEAK:.3f}  AND  ratio <= {T_RATIO:.2f}")

results = []
for qid in QUERY_IDS:
    s = match[qid]["scores"]["identity"]; r = sift_res[qid]; raw = match[qid]["raw"]
    present = (s["peak"] >= T_PEAK) and (s["ratio"] <= T_RATIO)
    xi, yi = int(round(s["x_sub"])), int(round(s["y_sub"]))
    xi = min(max(xi, 0), PW - 1); yi = min(max(yi, 0), PH - REGION)
    agree = bool(r["inliers"] >= 6 and abs(((r["top_left"][0] - s["x_sub"] + PW / 2) % PW) - PW / 2) <= 3 and abs(r["top_left"][1] - s["y_sub"]) <= 3)
    x, y = (xi % PW, yi) if present else (-1, -1)
    results.append({"query_id": qid, "x": int(x), "y": int(y), "present": bool(present),
                    "bp NCC peak": round(s["peak"], 3), "2nd peak": round(s["second"], 3), "ratio": round(s["ratio"], 2),
                    "raw NCC peak": round(raw["peak"], 3), "raw ratio": round(raw["ratio"], 2),
                    "NCC location (sub-px)": (round(s["x_sub"] % PW, 2), round(s["y_sub"], 2)),
                    "SIFT inliers": r["inliers"], "SIFT agrees (<=3px)": agree,
                    "crosses seam": bool(present and x + REGION > PW)})
res_df = pd.DataFrame(results)
print("\n=== Detection results ===")
print(res_df.to_string(index=False))
assert all((0 <= r["x"] < PW and 0 <= r["y"] <= PH - REGION) or (r["x"] == -1 and r["y"] == -1) for r in results)

md_table = "| query_id | x | y |\n|----------|------|-----|\n" + "\n".join(f"| {r['query_id']} | {r['x']} | {r['y']} |" for r in results)
print("\nMarkdown table (computed):\n" + md_table)
with open(os.path.join(Q4_OUT, "results.json"), "w") as f:
    json.dump({"results": results, "threshold_peak": T_PEAK, "threshold_ratio": T_RATIO, "markdown": md_table}, f, indent=2, default=str)
res_df[["query_id", "x", "y"]].to_csv(os.path.join(Q4_OUT, "coordinates.csv"), index=False)

# ----------------------------------------------------------------------
# 5. Photometric diagnosis of the present queries (what "altered in appearance" means)
# ----------------------------------------------------------------------
rows = []
for r in results:
    if not r["present"]:
        continue
    x, y = r["x"], r["y"]
    ref = pano_w[y:y + REGION, x:x + REGION].astype(np.float64)
    qp = match[r["query_id"]]["patch"].astype(np.float64)
    gains = []
    for c in range(3):
        a, b = np.polyfit(ref[..., c].ravel(), qp[..., c].ravel(), 1)
        gains.append((round(a, 3), round(b, 1)))
    pred = np.stack([gains[c][0] * ref[..., c] + gains[c][1] for c in range(3)], axis=2)
    resid = qp - pred
    lap_q = cv2.Laplacian(cv2.cvtColor(qp.astype(np.uint8), cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    lap_r = cv2.Laplacian(cv2.cvtColor(ref.astype(np.uint8), cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    rows.append({"query": r["query_id"], "gain/offset B": gains[0], "gain/offset G": gains[1], "gain/offset R": gains[2],
                 "residual std": round(resid.std(), 2), "Laplacian var query/region": round(lap_q / lap_r, 2),
                 "mean query": qp.mean().round(1), "mean region": ref.mean().round(1)})
print("\n=== Photometric relation query = gain * region + offset (per channel, after undoing the geometry) ===")
print(pd.DataFrame(rows).to_string(index=False))

# ----------------------------------------------------------------------
# 6. Annotated panorama and figures
# ----------------------------------------------------------------------
annot = pano.copy()
COLOR, TH = (0, 255, 255), 6
for r in results:
    if not r["present"]:
        continue
    x, y = r["x"], r["y"]
    x2 = x + REGION - 1
    if x2 < PW:
        cv2.rectangle(annot, (x, y), (x2, y + REGION - 1), COLOR, TH)
    else:                                                   # split at the seam: right part + left part
        cv2.rectangle(annot, (x, y), (PW - 1, y + REGION - 1), COLOR, TH)
        cv2.rectangle(annot, (0, y), (x2 - PW, y + REGION - 1), COLOR, TH)
    ty = y - 25 if y > 80 else y + REGION + 70
    cv2.putText(annot, r["query_id"], (x if x2 < PW else 10, ty), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 0), 12, cv2.LINE_AA)
    cv2.putText(annot, r["query_id"], (x if x2 < PW else 10, ty), cv2.FONT_HERSHEY_SIMPLEX, 2.2, COLOR, 5, cv2.LINE_AA)
assert annot.shape == (PH, PW, 3)
cv2.imwrite(os.path.join(Q4_OUT, "annotated_panorama.jpg"), annot, [cv2.IMWRITE_JPEG_QUALITY, 92])
cv2.imwrite(os.path.join(Q4_OUT, "annotated_panorama.png"), annot)
print(f"\nannotated panorama saved ({annot.shape[1]}x{annot.shape[0]})")

fig, ax = plt.subplots(1, 1, figsize=(20, 10))
ax.imshow(cv2.cvtColor(annot, cv2.COLOR_BGR2RGB)); ax.set_title("annotated panorama (6000x3000, shown downscaled)"); ax.axis("off")
plt.tight_layout(); plt.savefig(os.path.join(Q4_OUT, "fig_annotated_panorama.png"), dpi=80); plt.show()

# zoom on every detection: query (canonical) vs. panorama region, with the box
present = [r for r in results if r["present"]]
if present:
    fig, ax = plt.subplots(len(present), 3, figsize=(13, 4.3 * len(present)))
    ax = np.atleast_2d(ax)
    for i, r in enumerate(present):
        x, y = r["x"], r["y"]; qid = r["query_id"]
        ax[i, 0].imshow(cv2.cvtColor(queries[qid], cv2.COLOR_BGR2RGB)); ax[i, 0].set_title(f"{qid} as given ({queries[qid].shape[1]}x{queries[qid].shape[0]})")
        ax[i, 1].imshow(cv2.cvtColor(match[qid]["patch"], cv2.COLOR_BGR2RGB)); ax[i, 1].set_title("query brought to 180x180")
        ctx = pano_w[max(0, y - 90):y + REGION + 90, max(0, x - 90):x + REGION + 90].copy()
        ox, oy = x - max(0, x - 90), y - max(0, y - 90)
        cv2.rectangle(ctx, (ox, oy), (ox + REGION - 1, oy + REGION - 1), COLOR, 3)
        ax[i, 2].imshow(cv2.cvtColor(ctx, cv2.COLOR_BGR2RGB)); ax[i, 2].set_title(f"panorama at ({x},{y})" + ("  [crosses seam]" if r["crosses seam"] else ""))
        for a in ax[i]:
            a.axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(Q4_OUT, "fig_detections.png"), dpi=100); plt.show()

# band-passed correlation maps for all queries
fig, ax = plt.subplots(len(QUERY_IDS), 1, figsize=(18, 3.2 * len(QUERY_IDS)))
for a, qid in zip(ax, QUERY_IDS):
    s = match[qid]["score_map"]; sc = match[qid]["scores"]["identity"]
    a.imshow(s, cmap="magma", vmin=-0.2, vmax=1.0, aspect="auto"); a.plot(sc["x"], sc["y"], "c+", ms=14, mew=2)
    dec = "PRESENT" if (sc["peak"] >= T_PEAK and sc["ratio"] <= T_RATIO) else "absent"
    a.set_title(f"{qid}: band-pass NCC map, peak {sc['peak']:.3f} at ({sc['x'] % PW},{sc['y']}), 2nd {sc['second']:.3f}, ratio {sc['ratio']:.2f}  ->  {dec}")
    a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig(os.path.join(Q4_OUT, "fig_ncc_maps.png"), dpi=80); plt.show()

# peak and uniqueness ratio: real query vs. its negative controls
fig, ax = plt.subplots(1, 2, figsize=(16, 4.2))
xs = np.arange(len(QUERY_IDS)); wdt = 0.13
for j, v in enumerate(VARIANTS):
    lab = "identity (the real query)" if v == "identity" else v
    ax[0].bar(xs + (j - 2.5) * wdt, [match[q]["scores"][v]["peak"] for q in QUERY_IDS], wdt, label=lab)
    ax[1].bar(xs + (j - 2.5) * wdt, [match[q]["scores"][v]["ratio"] for q in QUERY_IDS], wdt, label=lab)
ax[0].axhline(T_PEAK, color="r", ls="--", label=f"threshold {T_PEAK:.2f}"); ax[0].set_ylabel("band-pass NCC peak"); ax[0].set_title("best correlation peak")
ax[1].axhline(T_RATIO, color="r", ls="--", label=f"threshold {T_RATIO:.2f}"); ax[1].set_ylabel("2nd best / best"); ax[1].set_title("uniqueness ratio (lower = more unique)")
for a in ax:
    a.set_xticks(xs); a.set_xticklabels(QUERY_IDS); a.legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(Q4_OUT, "fig_decision.png"), dpi=110); plt.show()
