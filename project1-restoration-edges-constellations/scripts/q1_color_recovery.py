# -*- coding: utf-8 -*-
"""
CS-GY 6643 Project 1 - Q1: Histogram Matching and Color Recovery
-----------------------------------------------------------------
Restore `distorted_nebula.png` using only the reference per-channel
histograms in `reference_rgb_histogram.csv`.

Pipeline
  1. Load the distorted image and the reference histogram.
  2. Diagnose the distortion (per-channel statistics, evidence that each
     channel was altered by a monotone tone curve).
  3. Per-channel histogram matching (CDF matching) -> restored image.
  4. Evaluate: histograms before/after vs reference, histogram distances,
     estimated tone curves, count of unrecoverable (collapsed) levels.

Everything reported below is produced programmatically; nothing is
hard-coded.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# ----------------------------------------------------------------------
# 0. Paths (edit DATA_DIR for Colab, e.g. after mounting Drive)
# ----------------------------------------------------------------------
DATA_DIR = os.environ.get("PIC_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "picture_files"))
OUT_DIR = os.environ.get("Q1_OUT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "q1"))
os.makedirs(OUT_DIR, exist_ok=True)

IMG_PATH = os.path.join(DATA_DIR, "distorted_nebula.png")
CSV_PATH = os.path.join(DATA_DIR, "reference_rgb_histogram.csv")

CHANNELS = ["red", "green", "blue"]
COLORS = ["tab:red", "tab:green", "tab:blue"]
LEVELS = np.arange(256)

# ----------------------------------------------------------------------
# 1. Load data
# ----------------------------------------------------------------------
distorted = np.array(Image.open(IMG_PATH).convert("RGB"))
H, W, _ = distorted.shape
N = H * W

ref_df = pd.read_csv(CSV_PATH).sort_values("intensity")
ref_hist = np.stack([ref_df[c].to_numpy(dtype=np.int64) for c in CHANNELS], axis=1)  # (256, 3)

print(f"Distorted image: {W}x{H}, {N} pixels, dtype={distorted.dtype}")
print("Reference histogram totals per channel:", ref_hist.sum(axis=0).tolist())
assert ref_hist.shape == (256, 3)
assert np.all(ref_hist.sum(axis=0) == N), "reference histogram must describe an image of the same size"


# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
def channel_hist(img):
    """Return (256, 3) integer histogram of an RGB uint8 image."""
    return np.stack([np.bincount(img[..., i].ravel(), minlength=256) for i in range(3)], axis=1)


def channel_stats(hist):
    """Mean / std / entropy per channel computed from a (256, 3) histogram."""
    p = hist / hist.sum(axis=0, keepdims=True)
    mean = (p * LEVELS[:, None]).sum(axis=0)
    std = np.sqrt((p * (LEVELS[:, None] - mean) ** 2).sum(axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -(np.where(p > 0, p * np.log2(p), 0.0)).sum(axis=0)
    used = (hist > 0).sum(axis=0)
    return mean, std, ent, used


def build_matching_lut(src_hist, ref_hist_1d):
    """
    Classic histogram matching for one channel.

    For every source level v we look for the reference level u whose
    cumulative distribution F_ref(u) is closest to F_src(v) (from above).
    Returns a 256-entry look-up table (monotone non-decreasing).
    """
    src_cdf = np.cumsum(src_hist) / src_hist.sum()
    ref_cdf = np.cumsum(ref_hist_1d) / ref_hist_1d.sum()
    lut = np.searchsorted(ref_cdf, src_cdf, side="left")
    return np.clip(lut, 0, 255).astype(np.uint8)


def build_mmse_lut(src_hist, ref_hist_1d):
    """
    Refined histogram matching for one channel.

    CDF matching tells us, for every distorted level v, the *range* of
    reference levels [a..b] whose probability mass equals the mass at v.
    When b > a several original levels were merged into v and cannot be told
    apart. Classic matching sends all of them to one end of the range, which
    biases the result. Here we send them to the count-weighted mean of the
    range instead: that is the value minimising the expected squared error
    against the (unknown) original, given only the histogram information.
    """
    src_cdf = np.cumsum(src_hist)
    ref_cdf = np.cumsum(ref_hist_1d)
    lut = np.zeros(256, dtype=np.float64)
    lo = 0  # first reference level not yet consumed
    for v in range(256):
        if src_hist[v] == 0:
            lut[v] = np.searchsorted(ref_cdf, src_cdf[v], side="left")
            continue
        hi = int(np.searchsorted(ref_cdf, src_cdf[v], side="left"))  # inclusive
        hi = min(hi, 255)
        w = ref_hist_1d[lo:hi + 1].astype(np.float64)
        lut[v] = (w * LEVELS[lo:hi + 1]).sum() / w.sum() if w.sum() > 0 else hi
        lo = hi + 1
    return np.clip(np.rint(lut), 0, 255).astype(np.uint8)


def histogram_match_rgb(img, ref_hist, mode="classic"):
    """Apply per-channel histogram matching. Returns (restored image, list of LUTs)."""
    src_hist = channel_hist(img)
    out = np.empty_like(img)
    luts = []
    for i in range(3):
        builder = build_matching_lut if mode == "classic" else build_mmse_lut
        lut = builder(src_hist[:, i], ref_hist[:, i])
        out[..., i] = lut[img[..., i]]
        luts.append(lut)
    return out, luts


def hist_distances(h1, h2):
    """L1 distance (as a fraction of pixels) and Earth Mover's distance in gray levels."""
    p1 = h1 / h1.sum(axis=0, keepdims=True)
    p2 = h2 / h2.sum(axis=0, keepdims=True)
    l1 = 0.5 * np.abs(p1 - p2).sum(axis=0)                  # 0 = identical, 1 = disjoint
    emd = np.abs(np.cumsum(p1, axis=0) - np.cumsum(p2, axis=0)).sum(axis=0)  # 1-D Wasserstein-1
    return l1, emd


# ----------------------------------------------------------------------
# 2. Diagnose the distortion
# ----------------------------------------------------------------------
dist_hist = channel_hist(distorted)

print("\n=== Per-channel statistics (distorted vs reference) ===")
d_mean, d_std, d_ent, d_used = channel_stats(dist_hist)
r_mean, r_std, r_ent, r_used = channel_stats(ref_hist)
stats_df = pd.DataFrame({
    "channel": CHANNELS,
    "dist_mean": d_mean.round(1), "ref_mean": r_mean.round(1),
    "dist_std": d_std.round(1), "ref_std": r_std.round(1),
    "dist_entropy_bits": d_ent.round(2), "ref_entropy_bits": r_ent.round(2),
    "dist_levels_used": d_used, "ref_levels_used": r_used,
    "dist_pct_at_0": (100 * dist_hist[0] / N).round(2),
    "dist_pct_at_255": (100 * dist_hist[255] / N).round(2),
})
print(stats_df.to_string(index=False))

# Evidence that each channel is a monotone remap of the reference:
# if the distorted histogram can be produced by merging *consecutive* reference
# levels, then a monotone non-decreasing tone curve explains the distortion exactly.
print("\n=== Is each distorted channel a monotone regrouping of the reference levels? ===")
group_info = {}
for i, c in enumerate(CHANNELS):
    vals = np.flatnonzero(dist_hist[:, i])
    j, consistent, groups = 0, True, []
    for v in vals:
        need, got, start = dist_hist[v, i], 0, j
        while j < 256 and got < need:
            got += ref_hist[j, i]
            j += 1
        groups.append((v, start, j - 1))
        consistent &= (got == need)
    consistent &= (j == 256)
    collapsed = [(v, a, b) for v, a, b in groups if b > a]
    lost_levels = sum(b - a for _, a, b in collapsed)
    lost_pixels = sum(dist_hist[v, i] for v, a, b in collapsed)
    group_info[c] = dict(consistent=consistent, groups=groups, collapsed=collapsed,
                         lost_levels=lost_levels, lost_pixels=lost_pixels)
    print(f"{c:5s}: consistent={consistent}, distinct levels in distorted={len(vals)}, "
          f"reference levels merged away={lost_levels}, "
          f"pixels inside merged groups={lost_pixels} ({100 * lost_pixels / N:.1f}%)")

# ----------------------------------------------------------------------
# 3. Restoration: per-channel histogram matching
# ----------------------------------------------------------------------
# Step 3a: classic CDF matching (the required component)
restored_classic, luts_classic = histogram_match_rgb(distorted, ref_hist, mode="classic")
# Step 3b: same matching, but merged groups are sent to their mean level (bias correction)
restored_mmse, luts_mmse = histogram_match_rgb(distorted, ref_hist, mode="mmse")

FINAL_MODE = "mmse"   # switch to "classic" to submit the plain histogram-matching result
restored = restored_mmse if FINAL_MODE == "mmse" else restored_classic
luts = luts_mmse if FINAL_MODE == "mmse" else luts_classic
rest_hist = channel_hist(restored)
assert restored.shape == distorted.shape and restored.dtype == np.uint8

Image.fromarray(restored_classic).save(os.path.join(OUT_DIR, "restored_nebula_classic.png"))
out_path = os.path.join(OUT_DIR, "restored_nebula.png")
Image.fromarray(restored).save(out_path)
print(f"\nFinal restored image ({FINAL_MODE}) saved to {out_path}  (shape {restored.shape})")

print("\n=== Classic vs MMSE-refined matching (mean / std per channel; reference in last columns) ===")
cm, cs, _, _ = channel_stats(channel_hist(restored_classic))
mm, ms, _, _ = channel_stats(channel_hist(restored_mmse))
print(pd.DataFrame({"channel": CHANNELS,
                    "classic_mean": cm.round(1), "mmse_mean": mm.round(1), "ref_mean": r_mean.round(1),
                    "classic_std": cs.round(1), "mmse_std": ms.round(1), "ref_std": r_std.round(1)}).to_string(index=False))
print("Pixels that differ between the two variants per channel:",
      (restored_classic != restored_mmse).sum(axis=(0, 1)).tolist())

# ----------------------------------------------------------------------
# 4. Evaluation
# ----------------------------------------------------------------------
print("\n=== Histogram distance to the reference (lower is better) ===")
l1_before, emd_before = hist_distances(dist_hist, ref_hist)
l1_cl, emd_cl = hist_distances(channel_hist(restored_classic), ref_hist)
l1_mm, emd_mm = hist_distances(channel_hist(restored_mmse), ref_hist)
dist_df = pd.DataFrame({
    "channel": CHANNELS,
    "L1_before": l1_before.round(4), "L1_classic": l1_cl.round(4), "L1_mmse": l1_mm.round(4),
    "EMD_before": emd_before.round(2), "EMD_classic": emd_cl.round(2), "EMD_mmse": emd_mm.round(2),
})
print(dist_df.to_string(index=False))

print("\n=== Per-channel statistics after restoration ===")
a_mean, a_std, a_ent, a_used = channel_stats(rest_hist)
after_df = pd.DataFrame({
    "channel": CHANNELS,
    "restored_mean": a_mean.round(1), "ref_mean": r_mean.round(1),
    "restored_std": a_std.round(1), "ref_std": r_std.round(1),
    "restored_levels_used": a_used, "ref_levels_used": r_used,
})
print(after_df.to_string(index=False))

# Per-pixel change magnitude
delta = restored.astype(np.int16) - distorted.astype(np.int16)
print("\nMean absolute per-pixel change per channel:", np.abs(delta).mean(axis=(0, 1)).round(1).tolist())

# ---- Figure 1: images side by side --------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
ax[0].imshow(distorted); ax[0].set_title("Distorted input"); ax[0].axis("off")
ax[1].imshow(restored); ax[1].set_title("Restored (histogram matching)"); ax[1].axis("off")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "fig_images.png"), dpi=120); plt.show()

# ---- Figure 2: histograms before / after / reference ----------------------
fig, ax = plt.subplots(3, 3, figsize=(15, 9), sharex=True)
titles = ["Distorted", "Restored", "Reference"]
for i, c in enumerate(CHANNELS):
    for j, h in enumerate([dist_hist, rest_hist, ref_hist]):
        ax[i, j].bar(LEVELS, h[:, i], width=1.0, color=COLORS[i])
        ax[i, j].set_yscale("log")
        ax[i, j].set_title(f"{titles[j]} - {c}")
        ax[i, j].set_ylabel("count (log)")
for a in ax[-1]:
    a.set_xlabel("intensity")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "fig_histograms.png"), dpi=120); plt.show()

# ---- Figure 3: CDF overlay (restored should sit on top of reference) -----
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for i, c in enumerate(CHANNELS):
    for h, lab, ls in [(dist_hist, "distorted", ":"), (rest_hist, "restored", "-"), (ref_hist, "reference", "--")]:
        ax[i].plot(LEVELS, np.cumsum(h[:, i]) / N, ls, label=lab, color=COLORS[i] if lab != "reference" else "k")
    ax[i].set_title(f"CDF - {c}"); ax[i].set_xlabel("intensity"); ax[i].set_ylabel("F(v)"); ax[i].legend()
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "fig_cdf.png"), dpi=120); plt.show()

# ---- Figure 4: the estimated correction curves (LUTs) ---------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for i, c in enumerate(CHANNELS):
    used = dist_hist[:, i] > 0
    ax[i].plot(LEVELS, LEVELS, "k--", lw=0.8, label="identity")
    ax[i].plot(LEVELS[used], luts_classic[i][used], ".-", color="gray", ms=3, label="classic matching LUT")
    ax[i].plot(LEVELS[used], luts_mmse[i][used], ".-", color=COLORS[i], ms=3, label="MMSE-refined LUT")
    ax[i].set_title(f"Correction curve - {c}"); ax[i].set_xlabel("distorted value"); ax[i].set_ylabel("restored value")
    ax[i].legend()
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "fig_luts.png"), dpi=120); plt.show()

# ---- Figure 5: zoomed crop to show local detail change --------------------
ch, cw = H // 4, W // 4
r0, c0 = H // 2 - ch // 2, W // 2 - cw // 2
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].imshow(distorted[r0:r0 + ch, c0:c0 + cw]); ax[0].set_title("Distorted (center crop)"); ax[0].axis("off")
ax[1].imshow(restored[r0:r0 + ch, c0:c0 + cw]); ax[1].set_title("Restored (center crop)"); ax[1].axis("off")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "fig_crop.png"), dpi=120); plt.show()

# ---- Table: unrecoverable (collapsed) groups ------------------------------
print("\n=== Largest collapsed groups (distorted value <- range of reference levels merged into it) ===")
for c in CHANNELS:
    top = sorted(group_info[c]["collapsed"], key=lambda t: -(t[2] - t[1]))[:5]
    print(f"{c:5s}:", ", ".join(f"{v} <- [{a}..{b}] ({b - a + 1} levels)" for v, a, b in top))
