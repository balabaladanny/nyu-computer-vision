# -*- coding: utf-8 -*-
"""
CS-GY 6643 Project 1 - Q3: Filtering and Edge Detection (no OpenCV, no library
filtering / gradient / edge functions - everything is implemented with NumPy
array arithmetic).

Pipeline
  1. Load, convert to gray.
  2. Pre-processing : impulse (salt & pepper) removal with a *conditional* 3x3
                      median implemented from scratch; light Gaussian smoothing
                      is folded into the derivative-of-Gaussian kernels.
  3. Edge response  : derivative-of-Gaussian gradient (separable convolution
                      written by hand) -> magnitude and orientation.
  4. Star suppression: a star is an isolated round peak on flat sky (local
                      maximum, round Hessian, annulus containing only sky); a
                      disk around every star removes its ring-shaped edge
                      response.  Small edge components far from any larger
                      structure are removed later as a second guard.
  5. Edge selection : non-maximum suppression + hysteresis (via connected
                      components) with thresholds derived from the measured
                      noise level; minimum component size.
  6. Evidence       : intermediate maps, noise / threshold statistics, edge
                      density, counts of suppressed responses, and comparison
                      with naive alternatives (global threshold, no star mask).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# ----------------------------------------------------------------------
# 0. Paths
# ----------------------------------------------------------------------
Q3_DIR = os.environ.get("PIC_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "picture_files"))
Q3_OUT = os.environ.get("Q3_OUT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "q3"))
os.makedirs(Q3_OUT, exist_ok=True)
IMG_PATH = os.path.join(Q3_DIR, "degraded_spacecraft.png")

# ----------------------------------------------------------------------
# 1. Load
# ----------------------------------------------------------------------
rgb = np.array(Image.open(IMG_PATH).convert("RGB")).astype(np.float64)
H, W, _ = rgb.shape
print(f"image {W}x{H}, channels: {rgb.shape[2]}")
print("per-channel fraction of exact 0 / 255 (impulses):",
      [(round((rgb[..., c] <= 1).mean() * 100, 3), round((rgb[..., c] >= 254).mean() * 100, 3)) for c in range(3)])


# ----------------------------------------------------------------------
# Helper functions (all from scratch)
# ----------------------------------------------------------------------
def neighborhood_stack(img, r):
    """(2r+1)^2 shifted copies of img (reflect padding) -> array (n, H, W)."""
    p = np.pad(img, r, mode="reflect")
    h, w = img.shape
    return np.stack([p[r + dy:r + dy + h, r + dx:r + dx + w] for dy in range(-r, r + 1) for dx in range(-r, r + 1)])


def conv_separable(img, k_row, k_col):
    """2-D convolution with a separable kernel k_col (vertical) x k_row (horizontal), reflect padding."""
    rr, rc = len(k_row) // 2, len(k_col) // 2
    out = np.zeros_like(img, dtype=np.float64)
    p = np.pad(img, ((0, 0), (rr, rr)), mode="reflect")
    for i, k in enumerate(k_row[::-1]):            # true convolution: flip the kernel
        out += k * p[:, i:i + img.shape[1]]
    tmp = out
    out = np.zeros_like(img, dtype=np.float64)
    p = np.pad(tmp, ((rc, rc), (0, 0)), mode="reflect")
    for i, k in enumerate(k_col[::-1]):
        out += k * p[i:i + img.shape[0], :]
    return out


def gaussian_kernels(sigma, truncate=3.5):
    """1-D Gaussian and its first and second derivatives, sampled on integers."""
    r = int(np.ceil(truncate * sigma))
    x = np.arange(-r, r + 1, dtype=np.float64)
    g = np.exp(-x ** 2 / (2 * sigma ** 2)); g /= g.sum()
    g1 = -x / sigma ** 2 * g                        # d/dx
    g2 = (x ** 2 / sigma ** 4 - 1 / sigma ** 2) * g  # d2/dx2
    g1 -= g1.mean(); g2 -= g2.mean()                # exact zero DC response
    # normalise so that the response to the ramp x is exactly 1 and to x^2/2 is exactly 1
    g1 /= (g1 * -x).sum(); g2 /= (g2 * x ** 2 / 2).sum()
    return g, g1, g2


def gradient_dog(img, sigma):
    """Derivative-of-Gaussian gradient. Returns gx, gy (x = columns, y = rows)."""
    g, g1, _ = gaussian_kernels(sigma)
    gx = conv_separable(img, g1, g)
    gy = conv_separable(img, g, g1)
    return gx, gy


def hessian_dog(img, sigma):
    """Scale-normalised Hessian components (sigma^2 * L_xx, L_yy, L_xy)."""
    g, g1, g2 = gaussian_kernels(sigma)
    lxx = conv_separable(img, g2, g) * sigma ** 2
    lyy = conv_separable(img, g, g2) * sigma ** 2
    lxy = conv_separable(img, g1, g1) * sigma ** 2
    return lxx, lyy, lxy


def conditional_median(img, mask, r=1):
    """Replace only the pixels in `mask` by the median of their (2r+1)^2 neighbourhood."""
    med = np.median(neighborhood_stack(img, r), axis=0)
    return np.where(mask, med, img)


def dilate(mask, r):
    """Binary dilation with a (2r+1)x(2r+1) square (max over the neighbourhood)."""
    return neighborhood_stack(mask.astype(np.float64), r).max(axis=0) > 0


def dilate_disk(mask, r):
    """Binary dilation with a disk of radius r."""
    p = np.pad(mask, r); h, w = mask.shape
    out = np.zeros_like(mask)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy * dy + dx * dx <= r * r:
                out |= p[r + dy:r + dy + h, r + dx:r + dx + w]
    return out


def connected_components(mask):
    """
    8-connected component labelling from scratch: every foreground pixel starts
    with its own flat index as label; labels are repeatedly replaced by the
    minimum label in the 8-neighbourhood, with pointer jumping (label = label of
    the label) so that long chains converge in O(log n) sweeps.
    Returns (labels, n) with labels in 1..n (0 = background).
    """
    h, w = mask.shape
    idx = np.arange(h * w).reshape(h, w)
    BIG = h * w
    lab = np.where(mask, idx, BIG)
    while True:
        p = np.pad(lab, 1, constant_values=BIG)
        new = lab.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                new = np.minimum(new, p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w])
        new = np.where(mask, new, BIG)
        flat = new.ravel()
        # pointer jumping: follow label -> label-of-that-pixel until fixed point
        for _ in range(64):
            nxt = np.where(flat < BIG, flat[np.minimum(flat, BIG - 1)], BIG)
            nxt = np.where(mask.ravel(), np.minimum(flat, nxt), BIG)
            if np.array_equal(nxt, flat):
                break
            flat = nxt
        new = flat.reshape(h, w)
        if np.array_equal(new, lab):
            break
        lab = new
    roots = np.unique(lab[mask])
    remap = np.zeros(BIG + 1, dtype=np.int64); remap[roots] = np.arange(1, len(roots) + 1)
    return np.where(mask, remap[np.minimum(lab, BIG)], 0), len(roots)


def non_maximum_suppression(mag, gx, gy):
    """Canny-style NMS with the gradient direction quantised to 0/45/90/135 degrees."""
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0
    p = np.pad(mag, 1, mode="constant")
    h, w = mag.shape
    def sh(dy, dx):
        return p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    n1 = np.where((ang < 22.5) | (ang >= 157.5), sh(0, 1),
         np.where(ang < 67.5, sh(1, 1),
         np.where(ang < 112.5, sh(1, 0), sh(1, -1))))
    n2 = np.where((ang < 22.5) | (ang >= 157.5), sh(0, -1),
         np.where(ang < 67.5, sh(-1, -1),
         np.where(ang < 112.5, sh(-1, 0), sh(-1, 1))))
    return (mag >= n1) & (mag >= n2) & (mag > 0)


def hysteresis(cand, mag, t_low, t_high):
    """Keep weak candidate pixels (>= t_low) only in components that contain a strong pixel (>= t_high)."""
    weak = cand & (mag >= t_low)
    strong = cand & (mag >= t_high)
    lab, n = connected_components(weak)
    keep = np.zeros(n + 1, bool); keep[np.unique(lab[strong])] = True; keep[0] = False
    return keep[lab], lab, n


def robust_sigma(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


# ----------------------------------------------------------------------
# 2. Pre-processing: impulse removal, gray conversion
# ----------------------------------------------------------------------
clean = np.empty_like(rgb)
imp_masks = []
for c in range(3):
    ch = rgb[..., c]
    imp = (ch <= 1) | (ch >= 254)             # impulses are exact 0 / 255; the scene never reaches those values
    imp_masks.append(imp)
    clean[..., c] = conditional_median(ch, imp, r=1)
gray = clean.mean(axis=2)                      # averaging the channels also reduces the (partly independent) noise
imp_any = np.any(imp_masks, axis=0)
print(f"impulse pixels replaced: {imp_any.sum()} ({imp_any.mean() * 100:.2f}% of pixels)")

# noise level of the gray image (MAD of a high-pass residual; the factor converts to pixel noise std)
hp = gray - 0.25 * (np.roll(gray, 1, 0) + np.roll(gray, -1, 0) + np.roll(gray, 1, 1) + np.roll(gray, -1, 1))
sigma_n = robust_sigma(hp) / np.sqrt(1 + 4 * 0.0625)      # var(hp) = sigma^2 (1 + 4/16) for white noise
print(f"estimated pixel noise std: {sigma_n:.2f}")

# ----------------------------------------------------------------------
# 3. Edge response: derivative-of-Gaussian gradient
# ----------------------------------------------------------------------
SIGMA_D = 1.2                                   # small: the image is already blurred (sigma ~ 2), thin struts must survive
gx, gy = gradient_dog(gray, SIGMA_D)
mag = np.hypot(gx, gy)

# noise std of one gradient component = sigma_n * ||kernel||  (kernel norm computed numerically)
g, g1, _ = gaussian_kernels(SIGMA_D)
k_norm = np.sqrt((np.outer(g, g1) ** 2).sum())
sigma_g = sigma_n * k_norm
print(f"gradient noise std per component: {sigma_g:.3f}  (kernel norm {k_norm:.3f})")

# ----------------------------------------------------------------------
# 4. Star suppression: isolated round peaks on flat sky
# ----------------------------------------------------------------------
# A star is (i) a local maximum with a significant peak above its surroundings,
# (ii) round (both Hessian eigenvalues negative and of similar size) and
# (iii) *isolated*: the annulus around it contains nothing but flat sky.
# Spacecraft details fail (iii) because their surroundings contain edges.
g_s = conv_separable(gray, *gaussian_kernels(1.0)[:1] * 2)          # lightly smoothed copy for peak finding
peak = (g_s == neighborhood_stack(g_s, 2).max(axis=0))
resp, iso = np.zeros_like(gray), np.zeros_like(gray)
for s_h in (1.4, 2.2):
    lxx, lyy, lxy = hessian_dog(gray, s_h)
    tr = lxx + lyy; disc = np.sqrt(np.maximum((lxx - lyy) ** 2 / 4 + lxy ** 2, 0))
    l1, l2 = tr / 2 - disc, tr / 2 + disc                                # l1 <= l2
    r_s = np.where(l2 < 0, np.sqrt(np.maximum(l1 * l2, 0)), 0)           # bright blob strength
    i_s = np.where(l1 < 0, l2 / np.where(l1 < 0, l1, -1), 0)            # roundness 0..1
    upd = r_s > resp; resp = np.where(upd, r_s, resp); iso = np.where(upd, i_s, iso)

PEAK_MIN = 2.5 * sigma_n            # minimum peak height above the local sky (catches faint stars)
ys, xs = np.nonzero(peak & (iso > 0.4) & (resp > 0))
R_ANN = 9
pad_g = np.pad(gray, R_ANN, mode="reflect"); pad_m = np.pad(mag, R_ANN, mode="reflect")
yy, xx = np.mgrid[-R_ANN:R_ANN + 1, -R_ANN:R_ANN + 1]; rr = np.hypot(yy, xx)
annulus = (rr >= 5.5) & (rr <= R_ANN)
star_centers = np.zeros_like(peak); star_radius = np.zeros(gray.shape, dtype=np.int64)
n_cand = len(ys); n_reject_iso = 0
for y, x in zip(ys, xs):
    win = pad_g[y:y + 2 * R_ANN + 1, x:x + 2 * R_ANN + 1]
    mwin = pad_m[y:y + 2 * R_ANN + 1, x:x + 2 * R_ANN + 1]
    ann = win[annulus]
    bg = np.median(ann); height = win[R_ANN, R_ANN] - bg
    if height < PEAK_MIN:
        continue
    ann_std = robust_sigma(ann)
    busy = (mwin[annulus] > 6 * sigma_g).mean()   # fraction of annulus pixels with strong gradient
    if ann_std > 2.5 * sigma_n or busy > 0.15:        # surroundings are not flat sky -> spacecraft detail
        n_reject_iso += 1
        continue
    prof = win[R_ANN, R_ANN:] - bg                     # half-maximum radius along +x
    below = np.nonzero(prof < height / 2)[0]
    r_half = int(below[0]) if len(below) else 4
    star_centers[y, x] = True
    star_radius[y, x] = int(np.clip(round(1.3 * r_half + 3), 4, 8))

n_stars = int(star_centers.sum())
star_mask = np.zeros_like(peak)
for r in np.unique(star_radius[star_centers]):
    star_mask |= dilate_disk(star_centers & (star_radius == r), int(r))
print(f"round peak candidates: {n_cand}, rejected as non-isolated (spacecraft detail): {n_reject_iso}, "
      f"stars accepted: {n_stars}; star mask covers {star_mask.mean() * 100:.2f}% of the image")

# ----------------------------------------------------------------------
# 5. Edge selection: NMS + hysteresis + component filtering
# ----------------------------------------------------------------------
K_HIGH, K_LOW = 6.0, 3.0                        # thresholds in units of the gradient noise std
T_HIGH, T_LOW = K_HIGH * sigma_g, K_LOW * sigma_g
print(f"hysteresis thresholds: high = {T_HIGH:.2f}, low = {T_LOW:.2f} (gradient units)")

mag_s = np.where(star_mask, 0.0, mag)           # remove star responses before selection
cand = non_maximum_suppression(mag_s, gx, gy)
edges_h, lab_e, n_e = hysteresis(cand, mag_s, T_LOW, T_HIGH)

# remove tiny / compact components (left-over star rings, noise specks)
MIN_SIZE = 8
lab_f, n_f = connected_components(edges_h)
sz = np.bincount(lab_f.ravel(), minlength=n_f + 1)
ys, xs = np.nonzero(edges_h)
ext = np.zeros(n_f + 1)
if n_f:
    l = lab_f[ys, xs]
    ymin = np.full(n_f + 1, H); ymax = np.zeros(n_f + 1); xmin = np.full(n_f + 1, W); xmax = np.zeros(n_f + 1)
    np.minimum.at(ymin, l, ys); np.maximum.at(ymax, l, ys); np.minimum.at(xmin, l, xs); np.maximum.at(xmax, l, xs)
    ext = np.maximum(ymax - ymin, xmax - xmin) + 1
keep = (sz >= MIN_SIZE) & ~((ext <= 9) & (sz < 40)); keep[0] = False
n_small = int((~keep[1:]).sum())
# second guard: a small component (< 60 px, extent <= 16 px) that does not touch the
# neighbourhood of any large structure is an isolated speck (left-over star ring / noise)
big = keep.copy(); big &= (sz >= 60)
near_big = dilate_disk(big[lab_f], 6)
small_c = keep & (sz < 60) & (ext <= 16)
touch = np.zeros(n_f + 1, bool); touch[np.unique(lab_f[near_big & edges_h])] = True
isolated = small_c & ~touch
keep &= ~isolated
edges = keep[lab_f]
n_removed = int((~keep[1:]).sum())
print(f"edge components before filtering: {n_f}; removed: {n_small} tiny/compact + {int(isolated.sum())} isolated specks; kept: {n_f - n_removed}")

# blur width: median 10-90% rise width of horizontal profiles across strong, near-vertical edges
sel = edges & (np.abs(gx) > 3 * np.abs(gy)) & (mag > np.percentile(mag[edges], 80))
ey, ex = np.nonzero(sel); ok = (ex > 8) & (ex < W - 9)
widths = []
for y, x in zip(ey[ok][:400], ex[ok][:400]):
    seg = gray[y, x - 8:x + 9]; lo, hi = seg.min(), seg.max()
    i10 = np.argmax(seg > lo + 0.1 * (hi - lo)) if gx[y, x] > 0 else np.argmax(seg < hi - 0.1 * (hi - lo))
    i90 = np.argmax(seg > lo + 0.9 * (hi - lo)) if gx[y, x] > 0 else np.argmax(seg < hi - 0.9 * (hi - lo))
    widths.append(abs(int(i90) - int(i10)))
print(f"median 10-90% rise width across strong edges: {np.median(widths):.1f} px  (Gaussian blur sigma ~ {np.median(widths) / 2.56:.1f} px)")

edge_map = (edges.astype(np.uint8) * 255)
assert edge_map.shape == (900, 900) and set(np.unique(edge_map)).issubset({0, 255})
Image.fromarray(edge_map).save(os.path.join(Q3_OUT, "edge_map.png"))
print(f"edge pixels: {edges.sum()} ({edges.mean() * 100:.2f}% of the image)  -> saved {os.path.join(Q3_OUT, 'edge_map.png')}")

# ----------------------------------------------------------------------
# 6. Evidence
# ----------------------------------------------------------------------
# --- alternatives for comparison (same gradient, different selection) ---
alt = {}
# (a) global threshold on the raw gradient magnitude (no NMS, no star mask)
alt["global threshold (no NMS, no star mask)"] = mag > T_HIGH
# (b) NMS + hysteresis but without star suppression / component filtering
c_b = non_maximum_suppression(mag, gx, gy)
alt["NMS + hysteresis, no star suppression"], _, _ = hysteresis(c_b, mag, T_LOW, T_HIGH)
# (c) final
alt["final (star mask + component filter)"] = edges
sky_region = star_mask | ((gray < np.percentile(gray, 50)) & ~dilate_disk(mag > T_HIGH, 6))
rows = []
for name, e in alt.items():
    rows.append({"variant": name, "edge pixels": int(e.sum()), "density %": round(e.mean() * 100, 2),
                 "edge pixels inside star masks": int((e & star_mask).sum()),
                 "% of edge pixels inside star masks": round((e & star_mask).sum() / max(e.sum(), 1) * 100, 1)})
print("\n=== Comparison of selection strategies (same gradient) ===")
print(pd.DataFrame(rows).to_string(index=False))

def stretch(x, lo=None, hi=None, gamma=0.5):
    lo = x.min() if lo is None else lo; hi = x.max() if hi is None else hi
    return np.clip((x - lo) / (hi - lo + 1e-9), 0, 1) ** gamma

fig, ax = plt.subplots(2, 3, figsize=(18, 12))
ax[0, 0].imshow(rgb.astype(np.uint8)); ax[0, 0].set_title("input (degraded)")
ax[0, 1].imshow(stretch(gray, 0, 255), cmap="gray"); ax[0, 1].set_title(f"impulses removed ({imp_any.sum()} px), gray, stretched")
ax[0, 2].imshow(stretch(mag, 0, np.percentile(mag, 99.5)), cmap="magma"); ax[0, 2].set_title(f"gradient magnitude (DoG, sigma={SIGMA_D})")
ov = np.stack([stretch(gray, 0, 255)] * 3, axis=2); ov[star_mask] = ov[star_mask] * 0.3 + np.array([1.0, 0.2, 0.2]) * 0.7
ax[1, 0].imshow(ov); ax[1, 0].set_title(f"star mask ({n_stars} isolated round peaks)")
ax[1, 1].imshow(cand & (mag_s >= T_LOW), cmap="gray"); ax[1, 1].set_title("NMS candidates above the low threshold")
ax[1, 2].imshow(edge_map, cmap="gray"); ax[1, 2].set_title(f"final edge map ({edges.mean() * 100:.2f}% pixels)")
for a in ax.ravel():
    a.axis("off")
plt.tight_layout(); plt.savefig(os.path.join(Q3_OUT, "fig_pipeline.png"), dpi=100); plt.show()

fig, ax = plt.subplots(1, 1, figsize=(10, 10))
ax.imshow(edge_map, cmap="gray", interpolation="nearest"); ax.set_title("Final 900x900 binary edge map"); ax.axis("off")
plt.tight_layout(); plt.savefig(os.path.join(Q3_OUT, "fig_edge_map.png"), dpi=100); plt.show()

# overlay + crops
over = np.stack([stretch(gray, 0, 255)] * 3, axis=2)
over[edges] = [1.0, 0.1, 0.1]
crops = {"dish rim + feed": np.s_[330:530, 380:580], "bus + struts": np.s_[330:530, 220:420], "boom (thin lines)": np.s_[600:800, 380:580], "sky": np.s_[50:250, 620:820]}
fig, ax = plt.subplots(2, 4, figsize=(20, 10))
for i, (name, sl) in enumerate(crops.items()):
    ax[0, i].imshow(stretch(gray[sl], 0, 255), cmap="gray"); ax[0, i].set_title(name)
    ax[1, i].imshow(over[sl]); ax[1, i].set_title("edges overlaid")
    ax[0, i].axis("off"); ax[1, i].axis("off")
plt.tight_layout(); plt.savefig(os.path.join(Q3_OUT, "fig_crops.png"), dpi=100); plt.show()

fig, ax = plt.subplots(1, 3, figsize=(18, 6))
for a, (name, e) in zip(ax, alt.items()):
    a.imshow(e, cmap="gray"); a.set_title(f"{name}\n{e.mean() * 100:.2f}% edge pixels"); a.axis("off")
plt.tight_layout(); plt.savefig(os.path.join(Q3_OUT, "fig_variants.png"), dpi=100); plt.show()

# gradient histogram with thresholds
fig, ax = plt.subplots(1, 1, figsize=(8, 4))
ax.hist(mag.ravel(), bins=200, range=(0, np.percentile(mag, 99.9)), log=True, color="gray")
ax.axvline(T_LOW, color="orange", label=f"low = {K_LOW} sigma_g"); ax.axvline(T_HIGH, color="red", label=f"high = {K_HIGH} sigma_g")
ax.set_xlabel("gradient magnitude"); ax.set_ylabel("count (log)"); ax.set_title("gradient magnitude histogram and hysteresis thresholds"); ax.legend()
plt.tight_layout(); plt.savefig(os.path.join(Q3_OUT, "fig_gradient_hist.png"), dpi=100); plt.show()
