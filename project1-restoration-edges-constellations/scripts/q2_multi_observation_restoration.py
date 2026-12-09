# -*- coding: utf-8 -*-
"""
CS-GY 6643 Project 1 - Q2: Multi-Observation Image Restoration
---------------------------------------------------------------
Five observations of the same scene, each with a different mixture of blur,
noise and intensity degradation. Reconstruct the clean 1024x810 image.

Pipeline (everything is estimated from the observations themselves)
  1. Geometry     : phase correlation (global + per quadrant), flip/rotation
                    test, galaxy centroid  -> observations are pixel-aligned.
  2. Photometry   : per-channel monotone tone curve of every observation with
                    respect to a reference observation (isotonic LUT fit on
                    heavily blurred images; a parametric gamma fit is reported
                    for interpretation).  Inverse curves bring all observations
                    to the same intensity scale.
  3. Degradations : noise level per observation and channel, impulse (salt /
                    pepper) pixels, clipped pixels, blur (PSF) relative to the
                    sharpest observation, additive row banding.
  4. Fusion       : multi-band Wiener fusion.  Every observation contributes to
                    every frequency band in proportion to (signal transfer)^2 /
                    (local noise variance), masked where it is clipped or
                    impulsive.  An adaptive Wiener shrinkage of each band
                    suppresses the residual noise in flat regions.
  5. Evidence     : residual statistics, sharpness / noise of the result versus
                    every input, contribution maps, and a synthetic
                    re-degradation test in which the estimated degradation
                    models are applied to a pseudo-clean image and the whole
                    pipeline is scored with PSNR / SSIM.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage, optimize
from skimage.registration import phase_cross_correlation
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# ----------------------------------------------------------------------
# 0. Paths
# ----------------------------------------------------------------------
Q2_DIR = os.environ.get("PIC_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "picture_files"))
Q2_OUT = os.environ.get("Q2_OUT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "q2"))
os.makedirs(Q2_OUT, exist_ok=True)
OBS_PATHS = [os.path.join(Q2_DIR, f"observation_{i}.png") for i in range(1, 6)]
OBS_NAMES = [f"obs{i}" for i in range(1, 6)]
CH_NAMES = ["R", "G", "B"]
RNG = np.random.RandomState(0)

# ----------------------------------------------------------------------
# 1. Load and inspect
# ----------------------------------------------------------------------
observations = [np.array(Image.open(p).convert("RGB")).astype(np.float64) for p in OBS_PATHS]
H, W, _ = observations[0].shape
assert all(o.shape == (H, W, 3) for o in observations)
print(f"{len(observations)} observations of size {W}x{H}")

fig, ax = plt.subplots(1, 5, figsize=(20, 3.6))
for a, o, n in zip(ax, observations, OBS_NAMES):
    a.imshow(np.clip(o, 0, 255).astype(np.uint8)); a.set_title(n); a.axis("off")
plt.tight_layout(); plt.savefig(os.path.join(Q2_OUT, "fig_inputs.png"), dpi=110); plt.show()

basic = pd.DataFrame({
    "obs": OBS_NAMES,
    "mean_R": [o[..., 0].mean().round(1) for o in observations],
    "mean_G": [o[..., 1].mean().round(1) for o in observations],
    "mean_B": [o[..., 2].mean().round(1) for o in observations],
    "std": [o.std().round(1) for o in observations],
    "pct_pixels_0": [((o == 0).all(axis=2).mean() * 100).round(2) for o in observations],
    "pct_pixels_255": [((o >= 255).any(axis=2).mean() * 100).round(3) for o in observations],
})
print(basic.to_string(index=False))


# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
def gray(img):
    return img.mean(axis=2)


def gauss(img, s):
    """Gaussian blur of a 2-D or 3-D (per channel) array; s=0 returns the input."""
    if s <= 0.05:
        return img.copy()
    if img.ndim == 3:
        return np.stack([ndimage.gaussian_filter(img[..., c], s) for c in range(img.shape[2])], axis=2)
    return ndimage.gaussian_filter(img, s)


def robust_std(x):
    """1.4826 * median absolute deviation."""
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return np.nan
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def pava(y, w):
    """Pool-adjacent-violators: weighted isotonic (non-decreasing) regression."""
    y = list(map(float, y)); w = list(map(float, w))
    vals, wts, cnt = [], [], []
    for yi, wi in zip(y, w):
        vals.append(yi); wts.append(wi); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / (wts[-2] + wts[-1])
            c = cnt[-2] + cnt[-1]; ww = wts[-2] + wts[-1]
            vals[-2:] = [v]; wts[-2:] = [ww]; cnt[-2:] = [c]
    out = []
    for v, c in zip(vals, cnt):
        out.extend([v] * c)
    return np.array(out)


class ToneCurve:
    """Monotone tone curve y = f(x) stored as a LUT on x in [0, 255] (one channel)."""

    MIN_SLOPE = 0.02

    def __init__(self, xs, ys):
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        # enforce strict monotonicity so that the inverse is well defined
        ys = np.maximum.accumulate(ys) + 1e-6 * np.arange(len(ys))
        self.xs, self.ys = xs, ys
        # end slopes from a linear fit over the outer 15% of the support (robust to flat PAVA steps)
        m = max(3, int(0.15 * len(xs)))
        self.s_lo = max(np.polyfit(xs[:m], ys[:m], 1)[0], self.MIN_SLOPE)
        self.s_hi = max(np.polyfit(xs[-m:], ys[-m:], 1)[0], self.MIN_SLOPE)

    def forward(self, x):
        y = np.interp(x, self.xs, self.ys)
        y = np.where(x < self.xs[0], self.ys[0] + (x - self.xs[0]) * self.s_lo, y)
        y = np.where(x > self.xs[-1], self.ys[-1] + (x - self.xs[-1]) * self.s_hi, y)
        return y

    def inverse(self, y):
        x = np.interp(y, self.ys, self.xs)
        x = np.where(y < self.ys[0], self.xs[0] + (y - self.ys[0]) / self.s_lo, x)
        x = np.where(y > self.ys[-1], self.xs[-1] + (y - self.ys[-1]) / self.s_hi, x)
        return np.clip(x, -64, 512)

    def inverse_slope(self, y):
        """d x / d y at observed value y: noise amplification factor of the inverse."""
        eps = 0.5
        return np.abs(self.inverse(y + eps) - self.inverse(y - eps)) / (2 * eps)

    def zero_is_clipped(self):
        """True when a whole range of scene values collapses onto observed value 0."""
        return bool(self.forward(np.array([4.0]))[0] < 0.5)


def fit_tone_curve(x_ref, y_obs, valid, nbins=128):
    """
    Fit a monotone LUT y = f(x) from paired pixels (x_ref, y_obs) using binned
    means + isotonic regression.  x_ref and y_obs must already be smoothed so
    that noise and blur differences do not bias the relation.
    """
    x = x_ref[valid]; y = y_obs[valid]
    if x.size < 2000:                       # not enough evidence: identity
        return ToneCurve([0.0, 255.0], [0.0, 255.0])
    edges = np.linspace(x.min(), x.max() + 1e-6, nbins + 1)
    idx = np.clip(np.digitize(x, edges) - 1, 0, nbins - 1)
    cnt = np.bincount(idx, minlength=nbins)
    sx = np.bincount(idx, weights=x, minlength=nbins)
    sy = np.bincount(idx, weights=y, minlength=nbins)
    keep = cnt >= 20
    if keep.sum() < 4:
        return ToneCurve([0.0, 255.0], [0.0, 255.0])
    xs = sx[keep] / cnt[keep]; ys = sy[keep] / cnt[keep]
    ys = pava(ys, cnt[keep])
    return ToneCurve(xs, ys)


def fit_gamma(x_ref, y_obs, valid):
    """Parametric y = c * (x/255)^g * 255 + d, for interpretation only."""
    x = x_ref[valid]; y = y_obs[valid]
    if x.size < 2000:
        return np.array([np.nan, np.nan, np.nan]), np.nan
    f = lambda p, x: p[0] * (np.clip(x, 0, None) / 255) ** p[1] * 255 + p[2]
    p, _ = optimize.leastsq(lambda p: f(p, x) - y, [1.0, 1.0, 0.0], maxfev=5000)
    rms = np.sqrt(np.mean((f(p, x) - y) ** 2))
    return p, rms


def psnr(a, b):
    return peak_signal_noise_ratio(np.clip(a, 0, 255).astype(np.uint8), np.clip(b, 0, 255).astype(np.uint8), data_range=255)


def ssim(a, b):
    return structural_similarity(np.clip(a, 0, 255).astype(np.uint8), np.clip(b, 0, 255).astype(np.uint8), channel_axis=2, data_range=255)


# ----------------------------------------------------------------------
# 2. Geometry: are the observations aligned?
# ----------------------------------------------------------------------
def analyze_geometry(obs_list, ref_idx=0):
    g = [gray(o) for o in obs_list]
    g = [gauss(x, 1.0) for x in g]
    grad = [np.hypot(ndimage.sobel(x, 0), ndimage.sobel(x, 1)) for x in g]
    rows = []
    for k in range(len(obs_list)):
        shift, err, _ = phase_cross_correlation(grad[ref_idx], grad[k], upsample_factor=20)
        quads = []
        for i in range(2):
            for j in range(2):
                sl = (slice(i * H // 2, (i + 1) * H // 2), slice(j * W // 2, (j + 1) * W // 2))
                s, _, _ = phase_cross_correlation(grad[ref_idx][sl], grad[k][sl], upsample_factor=10)
                quads.append(np.hypot(*s))
        smooth = gauss(g[k], 15)
        cy, cx = np.unravel_index(smooth.argmax(), smooth.shape)
        corr = {"identity": np.corrcoef(g[ref_idx].ravel(), g[k].ravel())[0, 1],
                "flip_lr": np.corrcoef(g[ref_idx][:, ::-1].ravel(), g[k].ravel())[0, 1],
                "flip_ud": np.corrcoef(g[ref_idx][::-1].ravel(), g[k].ravel())[0, 1],
                "rot180": np.corrcoef(g[ref_idx][::-1, ::-1].ravel(), g[k].ravel())[0, 1]}
        rows.append({"obs": OBS_NAMES[k], "shift_dy": round(shift[0], 2), "shift_dx": round(shift[1], 2),
                     "max_quadrant_shift": round(max(quads), 2), "galaxy_centroid": (int(cy), int(cx)),
                     **{f"corr_{a}": round(b, 3) for a, b in corr.items()}})
    return pd.DataFrame(rows)


geom = analyze_geometry(observations)
print("\n=== Geometric relation to obs1 ===")
print(geom.to_string(index=False))
ALIGNED = (geom["max_quadrant_shift"].max() < 0.5) and (np.abs(geom[["shift_dy", "shift_dx"]].values).max() < 0.5)
print("\nAll observations pixel-aligned (no translation / scale / rotation / flip):", ALIGNED)


# ----------------------------------------------------------------------
# 3. Degradation analysis + restoration (packaged so it can be re-run on synthetic data)
# ----------------------------------------------------------------------
BAND_SIGMAS = [1.0, 2.0, 4.0, 8.0]        # band k = G_{s_{k-1}} - G_{s_k}; last band = G_8 residual


def band_split(img, sigmas=BAND_SIGMAS):
    """Laplacian-pyramid-like decomposition at full resolution (list of bands, same shape)."""
    bands, prev = [], img
    for s in sigmas:
        low = gauss(img, s)
        bands.append(prev - low)
        prev = low
    bands.append(prev)
    return bands


def band_noise_gain(sigmas=BAND_SIGMAS):
    """||b_k||^2: variance of each band when the input is unit white noise."""
    d = np.zeros((129, 129)); d[64, 64] = 1.0
    return [float((b ** 2).sum()) for b in band_split(d, sigmas)]


BAND_GAIN = band_noise_gain()


def restore(obs_list, ref_idx=2, n_pass=2, verbose=True, sharp_ref=4):
    """
    Full Q2 pipeline.  Returns dict with the reconstruction and all estimated
    degradation parameters (used for the discussion and the synthetic test).
    ref_idx   : observation whose intensity scale is taken as the target scale.
    sharp_ref : observation used as resolution reference when fitting PSFs.
    """
    n = len(obs_list)
    raw = [o.astype(np.float64) for o in obs_list]
    info = {"ref_idx": ref_idx}

    # ---- 3a/3b. clipped pixels and photometric tone curves (two stages) ------
    # Stage 1 mask: saturated pixels (>=254) are always invalid; exact-zero pixels
    # are only treated as clipped when an observation has an implausibly large
    # share of them (a tone curve that maps a whole range of scene values to 0).
    # Stage 2 re-derives the dark-clipping rule from the fitted curve itself:
    # zeros are clipped iff the curve maps scene value 4 to below 0.5.
    S_FIT = 3.0
    ref_blur = gauss(raw[ref_idx], S_FIT)
    bright_clip = [(o >= 254).any(axis=2) for o in raw]
    zero_all = [(o <= 0).all(axis=2) for o in raw]
    clipped = [bright_clip[k] | (zero_all[k] if zero_all[k].mean() > 0.20 else False) for k in range(n)]

    def fit_all_curves(clipped_masks):
        curves, gammas = [], []
        for k in range(n):
            if k == ref_idx:
                curves.append([ToneCurve([0, 255], [0, 255]) for _ in range(3)]); gammas.append([(1, 1, 0, 0)] * 3)
                continue
            valid = ~ndimage.binary_dilation(clipped_masks[k] | clipped_masks[ref_idx], iterations=int(2.5 * S_FIT))
            obs_blur = gauss(raw[k], S_FIT)
            cc, gg = [], []
            for c in range(3):
                cc.append(fit_tone_curve(ref_blur[..., c], obs_blur[..., c], valid))
                p, rms = fit_gamma(ref_blur[..., c], obs_blur[..., c], valid)
                gg.append((p[0], p[1], p[2], rms))
            curves.append(cc); gammas.append(gg)
        return curves, gammas

    curves, gammas = fit_all_curves(clipped)
    for k in range(n):
        dark = np.zeros((H, W), bool)
        for c in range(3):
            if curves[k][c].zero_is_clipped():
                dark |= raw[k][..., c] <= 0
        clipped[k] = bright_clip[k] | dark
    curves, gammas = fit_all_curves(clipped)
    info["curves"], info["gammas"] = curves, gammas

    # ---- 3c. bring every observation to the reference scale ---------------
    def normalize(k, img):
        out = np.empty_like(img); slope = np.empty_like(img)
        for c in range(3):
            out[..., c] = curves[k][c].inverse(img[..., c])
            slope[..., c] = np.abs(curves[k][c].inverse_slope(gauss(img[..., c], 1.5)))
        return out, slope

    # ---- 3d. row banding (additive, estimated in the raw domain from sky pixels)
    banding = [np.zeros(H) for _ in range(n)]
    # initial estimate of the scene: masked median of the normalized observations
    normed, slopes = zip(*[normalize(k, raw[k]) for k in range(n)])
    normed, slopes = list(normed), list(slopes)
    stack = np.stack(normed); msk = np.stack([~ndimage.binary_dilation(c, iterations=1) for c in clipped])
    stack_m = np.where(msk[..., None], stack, np.nan)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            x_hat = np.nanmedian(stack_m, axis=0)
    x_hat = np.where(np.isnan(x_hat), normed[ref_idx], x_hat)

    sky = gauss(gray(x_hat), 3) < np.percentile(gauss(gray(x_hat), 3), 60)
    for k in range(n):
        if k == ref_idx:
            continue
        pred = np.stack([curves[k][c].forward(x_hat[..., c]) for c in range(3)], axis=2)
        res = gray(raw[k] - pred); res[~sky | clipped[k]] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prof = np.nanmean(res, axis=1)
        prof = np.where(np.isnan(prof), 0, prof)
        prof = ndimage.gaussian_filter1d(prof, 10)
        if prof.std() > 1.0:          # only correct when a real banding signal is present
            banding[k] = prof - prof.mean()
    info["banding"] = banding
    raw_c = [raw[k] - banding[k][:, None, None] for k in range(n)]
    normed, slopes = zip(*[normalize(k, raw_c[k]) for k in range(n)])
    normed, slopes = list(normed), list(slopes)

    sigma = [np.array([3.0, 3.0, 3.0]) for _ in range(n)]      # raw-domain noise std per channel (initial guess)
    psf_sigma = [0.0] * n
    impulse = [np.zeros((H, W), bool) for _ in range(n)]
    impulse_core = [np.zeros((H, W), bool) for _ in range(n)]
    salt_rate = [0.0] * n
    result = x_hat

    for it in range(n_pass):
        # ---- 3e. PSF of every observation relative to the sharp reference ------
        bright = (gauss(gray(result), 2) > np.percentile(gray(result), 97))
        bright &= ~ndimage.binary_dilation(clipped[sharp_ref], iterations=6)
        bright = ndimage.binary_erosion(bright, iterations=4)
        src = gray(result)

        def fit_psf(target, mask):
            def cost(s):
                bl = gauss(src, s)
                A = np.vstack([bl[mask], np.ones(mask.sum())]).T
                coef, _, _, _ = np.linalg.lstsq(A, target[mask], rcond=None)
                return np.mean((A @ coef - target[mask]) ** 2)
            r = optimize.minimize_scalar(cost, bounds=(0.0, 6.0), method="bounded")
            return r.x, np.sqrt(r.fun)

        for k in range(n):
            m = bright & ~ndimage.binary_dilation(clipped[k] | impulse[k], iterations=4)
            psf_sigma[k], _ = fit_psf(gray(normed[k]), m)
        s_min = min(psf_sigma)
        psf_rel = [np.sqrt(max(s ** 2 - s_min ** 2, 0.0)) for s in psf_sigma]   # relative to sharpest

        # ---- 3f. noise + impulses from the residual against the model prediction
        for k in range(n):
            pred = np.stack([curves[k][c].forward(gauss(result[..., c], psf_rel[k])) for c in range(3)], axis=2)
            res = raw_c[k] - pred
            ok = ~ndimage.binary_dilation(clipped[k], iterations=2)
            sig = np.array([robust_std(res[..., c][ok]) for c in range(3)])
            sigma[k] = np.maximum(sig, 0.3)
            # impulses (salt / pepper) are gross outliers: far from the model prediction
            # AND far from their own 3x3 neighbourhood (stars are consistent with both)
            thr = np.maximum(6 * sigma[k], 40)[None, None, :]
            imp = (np.abs(res) > thr).any(axis=2) & ok
            own = gray(raw_c[k]); imp &= np.abs(own - ndimage.median_filter(own, 3)) > 40
            impulse_core[k] = imp
            impulse[k] = ndimage.binary_dilation(imp, iterations=1)
            # saturated pixels the model predicts to be dark are salt impulses (counted separately)
            salt_rate[k] = float(((raw_c[k] >= 254).any(axis=2) & (pred < 200).all(axis=2)).mean())

        # ---- 3g. multi-band Wiener fusion ----------------------------------
        valid = [~(clipped[k] | impulse[k]) for k in range(n)]
        filled = [np.where(valid[k][..., None], normed[k], result) for k in range(n)]
        bands = [band_split(filled[k]) for k in range(n)]
        ref_bands = band_split(result)
        nb = len(ref_bands)

        # signal transfer H_{k,b}: how much of band b survives the blur of observation k
        Hkb = np.ones((n, nb))
        for k in range(n):
            if psf_rel[k] < 0.05:
                continue
            blurred_bands = band_split(gauss(result, psf_rel[k]))
            for b in range(nb):
                A = ref_bands[b][bright]; B = blurred_bands[b][bright]
                Hkb[k, b] = np.clip((A * B).sum() / max((A * A).sum(), 1e-9), 0.0, 1.0)

        fused = np.zeros_like(result)
        contrib = np.zeros((n, nb))
        share_maps = np.zeros((n, H, W))
        for b in range(nb):
            s_b = BAND_SIGMAS[min(b, len(BAND_SIGMAS) - 1)]
            r_erode = int(np.ceil(1.5 * s_b)) + 1
            num = np.zeros_like(result); den = np.zeros_like(result)
            for k in range(n):
                m = ndimage.binary_erosion(valid[k], iterations=r_erode).astype(np.float64)
                m = gauss(m, s_b / 2)
                v = (sigma[k][None, None, :] ** 2) * BAND_GAIN[b] * slopes[k] ** 2 + 1e-3
                w = m[..., None] * (Hkb[k, b] ** 2) / v
                num += w * bands[k][b] / max(Hkb[k, b], 1e-3)
                den += w
                contrib[k, b] = w.mean()
                if b == 0:
                    share_maps[k] = w.mean(axis=2)
            ml = num / np.maximum(den, 1e-12)
            noise_var = 1.0 / np.maximum(den, 1e-12)
            if b < nb - 1:
                # adaptive Wiener shrinkage: local signal variance of the band
                loc = gauss(ml ** 2, 2 * s_b + 2) - noise_var
                S = np.maximum(loc, 1e-3)
                ml = ml * S / (S + noise_var)
            fused += ml
        share_maps /= np.maximum(share_maps.sum(axis=0, keepdims=True), 1e-12)
        result = fused
        if verbose:
            print(f"pass {it + 1}: noise sigma (raw domain, R/G/B) = " +
                  ", ".join(f"{OBS_NAMES[k]}: {np.round(sigma[k], 2).tolist()}" for k in range(n)))
            print(f"         PSF sigma vs sharpest = {np.round(psf_rel, 2).tolist()}, "
                  f"impulse pixels % = {[round(impulse_core[k].mean() * 100, 3) for k in range(n)]}")

    info.update(dict(sigma=sigma, psf_rel=psf_rel, psf_abs=psf_sigma, impulse=impulse, impulse_core=impulse_core, salt_rate=salt_rate, clipped=clipped,
                     normed=normed, valid=valid, Hkb=Hkb, contrib=contrib, share_maps=share_maps,
                     reconstruction=np.clip(result, 0, 255)))
    return info


print("\n=== Running the restoration on the five observations ===")
R = restore(observations)
recon = R["reconstruction"]
recon_u8 = np.rint(recon).astype(np.uint8)
assert recon_u8.shape == (810, 1024, 3)
Image.fromarray(recon_u8).save(os.path.join(Q2_OUT, "reconstruction.png"))
print("Saved", os.path.join(Q2_OUT, "reconstruction.png"), recon_u8.shape)

# ---- degradation summary tables --------------------------------------------
print("\n=== Estimated photometric model of each observation (y = c*(x/255)^g*255 + d, x = obs3 scale) ===")
rows = []
for k in range(5):
    for c in range(3):
        cc, gg, dd, rms = R["gammas"][k][c]
        rows.append({"obs": OBS_NAMES[k], "ch": CH_NAMES[c], "gain c": round(cc, 3), "gamma g": round(gg, 3),
                     "offset d": round(dd, 2), "fit rms": round(rms, 2)})
print(pd.DataFrame(rows).to_string(index=False))

print("\n=== Estimated noise / blur / invalid pixels ===")
summ = pd.DataFrame({
    "obs": OBS_NAMES,
    "noise_sigma_RGB (raw)": [np.round(s, 2).tolist() for s in R["sigma"]],
    "PSF_sigma_rel_sharpest": np.round(R["psf_rel"], 2),
    "clipped_%": [round(c.mean() * 100, 2) for c in R["clipped"]],
    "salt_%": [round(r * 100, 3) for r in R["salt_rate"]],
    "pepper/other_impulse_%": [round(c.mean() * 100, 3) for c in R["impulse_core"]],
    "banding_amp": [round(np.abs(b).max(), 2) for b in R["banding"]],
})
print(summ.to_string(index=False))
print("\nSignal transfer per band (rows = obs, cols = bands fine -> coarse):")
print(np.round(R["Hkb"], 3))
print("Mean fusion weight share per band (rows = obs):")
print(np.round(R["contrib"] / R["contrib"].sum(axis=0, keepdims=True), 3))

# ---- Figure: photometric curves ---------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
xs = np.linspace(0, 255, 256)
med_dev = []
for c in range(3):
    allc = np.stack([R["curves"][k][c].forward(xs) for k in range(5)])
    med = np.median(allc, axis=0); med_dev.append(np.abs(med - xs).max())
    for k in range(5):
        ax[c].plot(xs, allc[k], label=OBS_NAMES[k])
    ax[c].plot(xs, med, "k", lw=3, alpha=0.35, label="median of the 5 curves")
    ax[c].plot(xs, xs, "k--", lw=0.8); ax[c].set_ylim(-5, 260)
    ax[c].set_title(f"fitted tone curve, channel {CH_NAMES[c]}"); ax[c].set_xlabel("obs3 (reference) value"); ax[c].set_ylabel("observed value"); ax[c].legend()
plt.tight_layout(); plt.savefig(os.path.join(Q2_OUT, "fig_tone_curves.png"), dpi=110); plt.show()

print("\n=== Choice of the target intensity scale ===")
print("Max |median-of-five-curves - identity| per channel:", np.round(med_dev, 2).tolist())
print("Rank of obs3 among the five mappings (1 = darkest, 5 = brightest) at several scene values:")
tbl = []
for x0 in [5, 20, 50, 100, 150, 200, 250]:
    vals = [float(np.mean([R["curves"][k][c].forward(np.array([x0]))[0] for c in range(3)])) for k in range(5)]
    tbl.append({"scene value (obs3 scale)": x0, **{OBS_NAMES[k]: round(vals[k], 1) for k in range(5)},
                "median": round(float(np.median(vals)), 1), "rank of obs3": int(np.argsort(np.argsort(vals))[2]) + 1})
print(pd.DataFrame(tbl).to_string(index=False))

# ---- Figure: banding profile + PSF ------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
for k in range(5):
    if np.abs(R["banding"][k]).max() > 0:
        ax[0].plot(R["banding"][k], label=OBS_NAMES[k])
ax[0].set_title("estimated additive row banding (raw domain)"); ax[0].set_xlabel("row"); ax[0].set_ylabel("offset"); ax[0].legend()
ax[1].bar(OBS_NAMES, R["psf_rel"]); ax[1].set_title("Gaussian PSF sigma relative to the sharpest observation"); ax[1].set_ylabel("pixels")
plt.tight_layout(); plt.savefig(os.path.join(Q2_OUT, "fig_banding_psf.png"), dpi=110); plt.show()

# ---- Figure: normalized observations vs reconstruction (same scale) ---------
def stretch(img):
    """display stretch shared by all panels (gamma 0.5) so faint structure is visible"""
    return (np.clip(img, 0, 255) / 255) ** 0.5

fig, ax = plt.subplots(2, 3, figsize=(18, 9.5))
for k in range(5):
    a = ax.flat[k]; a.imshow(stretch(R["normed"][k])); a.set_title(f"{OBS_NAMES[k]} (normalized to reference scale)"); a.axis("off")
ax.flat[5].imshow(stretch(recon)); ax.flat[5].set_title("reconstruction"); ax.flat[5].axis("off")
plt.tight_layout(); plt.savefig(os.path.join(Q2_OUT, "fig_normalized_vs_recon.png"), dpi=100); plt.show()

fig, ax = plt.subplots(1, 1, figsize=(12, 9.5))
ax.imshow(recon_u8); ax.set_title("Final reconstruction (1024 x 810)"); ax.axis("off")
plt.tight_layout(); plt.savefig(os.path.join(Q2_OUT, "fig_reconstruction.png"), dpi=100); plt.show()

# ---- Figure: crops ----------------------------------------------------------
crops = {"galaxy core": (np.s_[430:610, 490:670]), "spiral arm": (np.s_[300:480, 560:740]), "star field": (np.s_[80:260, 80:260])}
fig, ax = plt.subplots(3, 6, figsize=(20, 10))
for r, (name, sl) in enumerate(crops.items()):
    for k in range(5):
        ax[r, k].imshow(stretch(R["normed"][k][sl])); ax[r, k].set_title(f"{OBS_NAMES[k]} - {name}", fontsize=9); ax[r, k].axis("off")
    ax[r, 5].imshow(stretch(recon[sl])); ax[r, 5].set_title(f"reconstruction - {name}", fontsize=9); ax[r, 5].axis("off")
plt.tight_layout(); plt.savefig(os.path.join(Q2_OUT, "fig_crops.png"), dpi=100); plt.show()

# ---- Figure: where does each observation contribute (finest band) ----------
fig, ax = plt.subplots(1, 5, figsize=(20, 3.6))
for k in range(5):
    im = ax[k].imshow(R["share_maps"][k], vmin=0, vmax=1, cmap="magma"); ax[k].set_title(f"weight share of {OBS_NAMES[k]} (finest band)"); ax[k].axis("off")
plt.colorbar(im, ax=ax.ravel().tolist(), fraction=0.01)
plt.savefig(os.path.join(Q2_OUT, "fig_weight_share.png"), dpi=110); plt.show()

# ----------------------------------------------------------------------
# 4. Evidence
# ----------------------------------------------------------------------
print("\n=== Residual check: each observation minus its re-degraded reconstruction (raw domain) ===")
rows = []
for k in range(5):
    pred = np.stack([R["curves"][k][c].forward(gauss(recon[..., c], R["psf_rel"][k])) for c in range(3)], axis=2)
    pred = pred + R["banding"][k][:, None, None]
    res = observations[k] - pred
    ok = R["valid"][k]
    rows.append({"obs": OBS_NAMES[k], "residual robust std (gray)": round(robust_std(gray(res)[ok]), 2),
                 "predicted noise std (gray)": round(float(np.sqrt((R['sigma'][k] ** 2).mean() / 3)), 2),
                 "residual mean": round(float(gray(res)[ok].mean()), 2)})
print(pd.DataFrame(rows).to_string(index=False))

print("\n=== Background noise (robust std of the fine-scale residual in sky pixels): inputs vs reconstruction ===")
sky_mask = gauss(gray(recon), 3) < np.percentile(gauss(gray(recon), 3), 40)
rows = []
for k in range(5):
    g = gray(R["normed"][k]); ok = R["valid"][k] & sky_mask
    rows.append({"image": OBS_NAMES[k] + " (normalized)", "sky noise std": round(robust_std((g - gauss(g, 2))[ok]), 2) if ok.sum() > 1000 else np.nan,
                 "valid sky pixels %": round(ok.sum() / sky_mask.sum() * 100, 1)})
g = gray(recon)
rows.append({"image": "reconstruction", "sky noise std": round(robust_std((g - gauss(g, 2))[sky_mask]), 2), "valid sky pixels %": 100.0})
print(pd.DataFrame(rows).to_string(index=False))


def radial_psd(img2d):
    """Radially averaged power spectrum (log10) of a 2-D patch, frequency in cycles/pixel."""
    p = img2d - img2d.mean()
    p = p * np.outer(np.hanning(p.shape[0]), np.hanning(p.shape[1]))
    F = np.abs(np.fft.fftshift(np.fft.fft2(p))) ** 2
    cy, cx = np.array(F.shape) // 2
    yy, xx = np.indices(F.shape)
    r = np.hypot(yy - cy, xx - cx).astype(int)
    prof = np.bincount(r.ravel(), F.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    freqs = np.arange(len(prof)) / F.shape[0]
    keep = freqs <= 0.5
    return freqs[keep], np.log10(prof[keep] + 1e-9)


core = np.s_[430:610, 490:670]           # fully inside the galaxy: every observation is valid here
fig, ax = plt.subplots(1, 1, figsize=(8, 4.5))
for k in range(5):
    f, pw = radial_psd(gray(R["normed"][k][core])); ax.plot(f, pw, label=f"{OBS_NAMES[k]} (normalized)")
f, pw = radial_psd(gray(recon[core])); ax.plot(f, pw, "k", lw=2.5, label="reconstruction")
ax.set_xlabel("spatial frequency (cycles / pixel)"); ax.set_ylabel("log10 power"); ax.set_title("radially averaged power spectrum, galaxy core crop"); ax.legend()
plt.tight_layout(); plt.savefig(os.path.join(Q2_OUT, "fig_power_spectrum.png"), dpi=110); plt.show()

# ---- Synthetic re-degradation test -----------------------------------------
print("\n=== Synthetic validation: degrade a pseudo-clean image with the estimated models, restore, score ===")
pseudo_clean = recon_u8.astype(np.float64)
synthetic = []
for k in range(5):
    img = gauss(pseudo_clean, R["psf_rel"][k])
    img = np.stack([R["curves"][k][c].forward(img[..., c]) for c in range(3)], axis=2)
    img = img + R["banding"][k][:, None, None]
    img = img + RNG.normal(0, 1, img.shape) * R["sigma"][k][None, None, :]
    salt = RNG.rand(H, W) < R["salt_rate"][k]; pepper = RNG.rand(H, W) < R["impulse_core"][k].mean()
    img[salt] = 255; img[pepper] = 0
    synthetic.append(np.clip(np.rint(img), 0, 255))
R_syn = restore(synthetic, verbose=False)
single = [np.where(R_syn["valid"][k][..., None], R_syn["normed"][k], R_syn["normed"][R_syn["ref_idx"]]) for k in range(5)]
rows = [{"image": OBS_NAMES[k] + " alone (normalized, invalid pixels taken from obs3)",
         "PSNR": round(psnr(single[k], pseudo_clean), 2), "SSIM": round(ssim(single[k], pseudo_clean), 4)} for k in range(5)]
naive = np.mean(single, axis=0)
rows.append({"image": "plain average of the five normalized obs", "PSNR": round(psnr(naive, pseudo_clean), 2), "SSIM": round(ssim(naive, pseudo_clean), 4)})
rows.append({"image": "pipeline reconstruction", "PSNR": round(psnr(R_syn["reconstruction"], pseudo_clean), 2), "SSIM": round(ssim(R_syn["reconstruction"], pseudo_clean), 4)})
print(pd.DataFrame(rows).to_string(index=False))

fig, ax = plt.subplots(1, 3, figsize=(18, 5))
ax[0].imshow(stretch(synthetic[1])); ax[0].set_title("synthetic obs2 (re-degraded pseudo-clean)"); ax[0].axis("off")
ax[1].imshow(stretch(R_syn["reconstruction"])); ax[1].set_title("pipeline output on synthetic set"); ax[1].axis("off")
ax[2].imshow(stretch(pseudo_clean)); ax[2].set_title("pseudo-clean target"); ax[2].axis("off")
plt.tight_layout(); plt.savefig(os.path.join(Q2_OUT, "fig_synthetic_test.png"), dpi=100); plt.show()
