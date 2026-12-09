"""Per-patch localisation: coarse rotation/scale template search -> discrete + continuous refinement -> verification features."""
import numpy as np, cv2
from scipy.optimize import minimize

PAD = 24                      # reflect padding around the sky image so windows near the border exist
ANGLES_COARSE = np.arange(0, 360, 10.0)
SCALES_COARSE = (0.88, 0.96, 1.04, 1.12)   # scale applied to the QUERY to bring it back to image scale (true value ~0.9-1.1)
SCALES_FINE = np.arange(0.84, 1.165, 0.04)   # measured true query->image scale: 0.85-1.10
SCALE_LO, SCALE_HI = 0.82, 1.18
CROP0, CROP1 = 5, 27          # central 22x22 crop of the rotated query: always valid pixels
KER7 = np.ones((7, 7), np.uint8)
KER11 = np.ones((11, 11), np.uint8)

_yy, _xx = np.mgrid[0:32, 0:32]
MASK = (((_xx - 15.5) ** 2 + (_yy - 15.5) ** 2) <= 15.5 ** 2)
NMASK = int(MASK.sum())
_ONES = np.ones(NMASK, np.float32)


def highpass(img, sigma=4.0):
    a = img.astype(np.float32)
    return a - cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_REFLECT) + 128.0


def pad(img):
    return cv2.copyMakeBorder(img, PAD, PAD, PAD, PAD, cv2.BORDER_REFLECT)


def warp_query(q, angle, scale, dx=0.0, dy=0.0):
    """Rotate/scale the 32x32 query about its centre (15.5,15.5) and shift by (dx,dy). Query pixel (16,16) then sits at (16+dx,16+dy)."""
    M = cv2.getRotationMatrix2D((15.5, 15.5), float(angle), float(scale))
    M[0, 2] += dx
    M[1, 2] += dy
    return cv2.warpAffine(q, M, (32, 32), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def masked_ncc(win, t):
    a = win[MASK]; b = t[MASK]
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else 0.0


def window(img_pad, x, y):
    """32x32 window whose pixel (16,16) is image pixel (x,y). Integer x,y in unpadded coordinates (clamped to the image)."""
    H, W = img_pad.shape[0] - 2 * PAD, img_pad.shape[1] - 2 * PAD
    x = min(max(int(x), 0), W - 1) + PAD; y = min(max(int(y), 0), H - 1) + PAD
    return img_pad[y - 16:y + 16, x - 16:x + 16]


def coarse_candidates(img_pad, q, angles=ANGLES_COARSE, scales=SCALES_COARSE, K=10, source="raw"):
    """Exhaustive rotation/scale template search with the 22x22 central crop. Returns up to K distinct candidates
    [(x, y, angle, scale, score, source)] in unpadded image coordinates."""
    H, W = img_pad.shape
    cands = {}
    for s in scales:
        for a in angles:
            t = np.ascontiguousarray(warp_query(q, a, s)[CROP0:CROP1, CROP0:CROP1])
            res = cv2.matchTemplate(img_pad, t, cv2.TM_CCOEFF_NORMED)
            dil = cv2.dilate(res, KER7)
            thr = res.max() - 0.15
            ys, xs = np.nonzero((res == dil) & (res >= thr))
            vals = res[ys, xs]
            if len(vals) > 150:
                o = np.argsort(-vals)[:150]; ys, xs, vals = ys[o], xs[o], vals[o]
            for x0, y0, v in zip(xs, ys, vals):
                key = (int(x0) + 11 - PAD, int(y0) + 11 - PAD)
                if key[0] < 0 or key[1] < 0 or key[0] >= W - 2 * PAD or key[1] >= H - 2 * PAD:
                    continue
                if v > cands.get(key, (-2,))[0]:
                    cands[key] = (float(v), float(a), float(s))
    items = sorted(cands.items(), key=lambda kv: -kv[1][0])
    top = []
    for (x, y), (v, a, s) in items:
        if all(abs(x - tx) > 6 or abs(y - ty) > 6 for tx, ty, *_ in top):
            top.append((x, y, a, s, v, source))
        if len(top) >= K:
            break
    return top


def merge_candidates(lists, radius=6):
    out = []
    for lst in lists:
        for c in lst:
            if all(abs(c[0] - o[0]) > radius or abs(c[1] - o[1]) > radius for o in out):
                out.append(c)
    return out


def refine_discrete(img_pad, q, x, y, a0, span=15.0, step=3.0, scales=SCALES_FINE, pos=2):
    """Fine grid over angle/scale/integer position with the full circular-mask NCC. Returns (ncc, angle, scale, x, y)."""
    best = (-2.0, a0, 1.0, x, y)
    angles = np.arange(a0 - span, a0 + span + 1e-6, step)
    wins = {(dx, dy): window(img_pad, x + dx, y + dy) for dy in range(-pos, pos + 1) for dx in range(-pos, pos + 1)}
    for s in scales:
        for a in angles:
            t = warp_query(q, a, s)
            tm = t[MASK]; tm = tm - tm.mean(); tn = float(np.sqrt((tm * tm).sum()))
            if tn == 0:
                continue
            for (dx, dy), w in wins.items():
                wm = w[MASK]; wm = wm - wm.mean(); wn = float(np.sqrt((wm * wm).sum()))
                c = float((wm * tm).sum() / (wn * tn)) if wn > 0 else 0.0
                if c > best[0]:
                    best = (c, float(a), float(s), x + dx, y + dy)
    return best


def refine_continuous(img_pad, q, ncc0, a, s, x, y):
    """Sub-pixel refinement of (angle, log-scale, dx, dy) with Powell on the masked NCC. Returns (ncc, angle, scale, dx, dy)."""
    w = window(img_pad, x, y)

    def f(p):
        t = warp_query(q, p[0], np.exp(p[1]), p[2], p[3])
        return -masked_ncc(w, t)

    s = min(max(s, SCALE_LO), SCALE_HI)
    p0 = np.array([a, np.log(s), 0.0, 0.0])
    try:
        r = minimize(f, p0, method="Powell", bounds=[(a - 8, a + 8), (np.log(SCALE_LO), np.log(SCALE_HI)), (-2, 2), (-2, 2)],
                     options=dict(xtol=1e-2, ftol=1e-5, maxfev=400))
        if -r.fun >= ncc0:
            return (float(-r.fun), float(r.x[0]), float(np.exp(r.x[1])), float(r.x[2]), float(r.x[3]))
    except Exception:
        pass
    return (ncc0, a, s, 0.0, 0.0)


def photometric_fit(win, t, gmin=0.7, gmax=1.4, omax=40.0, sigmas=(0.0, 0.7, 1.2, 1.8)):
    """Fit t ~ g * blur(win) + o with bounded gain/offset. Returns dict(rms, rms_rel, gain, offset, sigma)."""
    tm = t[MASK].astype(np.float64)
    tstd = float(tm.std()) + 1e-6
    best = None
    for sig in sigmas:
        wb = cv2.GaussianBlur(win, (0, 0), sig) if sig > 0 else win
        wm = wb[MASK].astype(np.float64)
        wc = wm - wm.mean(); tc = tm - tm.mean()
        den = float((wc * wc).sum())
        g = float((wc * tc).sum() / den) if den > 0 else 1.0
        g = min(max(g, gmin), gmax)
        o = float(tm.mean() - g * wm.mean())
        o = min(max(o, -omax), omax)
        r = tm - (g * wm + o)
        rms = float(np.sqrt((r * r).mean()))
        if best is None or rms < best["rms"]:
            best = dict(rms=rms, rms_rel=rms / tstd, gain=g, offset=o, sigma=float(sig))
    return best


_XN = ((_xx - 15.5) / 16.0).astype(np.float32)
_YN = ((_yy - 15.5) / 16.0).astype(np.float32)


def photometric_fit2(win, t, gmin=0.7, gmax=1.4, omax=40.0, ramp_max=0.2, sigmas=(0.0, 0.5, 0.8, 1.2, 1.6, 2.0), sat=250.0):
    """Fit t ~ (g0 + g1*x + g2*y) * blur(win) + o on non-saturated pixels, bounded parameters. x,y in [-1,1]."""
    valid = MASK & (t < sat) & (win < sat)
    if valid.sum() < 200:
        valid = MASK
    tv = t[valid].astype(np.float64); X = _XN[valid].astype(np.float64); Y = _YN[valid].astype(np.float64)
    best = None
    for sig in sigmas:
        wb = cv2.GaussianBlur(win, (0, 0), sig) if sig > 0 else win
        w = wb[valid].astype(np.float64)
        A = np.stack([w, w * X, w * Y, np.ones_like(w)], 1)
        try:
            g0, g1, g2, o = np.linalg.lstsq(A, tv, rcond=None)[0]
        except np.linalg.LinAlgError:
            continue
        g0 = min(max(g0, gmin), gmax); g1 = min(max(g1, -ramp_max), ramp_max); g2 = min(max(g2, -ramp_max), ramp_max)
        gw = (g0 + g1 * X + g2 * Y) * w
        o = min(max(float((tv - gw).mean()), -omax), omax)
        r = tv - (gw + o)
        rms = float(np.sqrt((r * r).mean()))
        if best is None or rms < best["rms2"]:
            best = dict(rms2=rms, gain2=float(g0), ramp2=float(np.hypot(g1, g2)), offset2=float(o), sigma2=float(sig), n_valid=int(valid.sum()))
    return best


def weighted_residual(win, t, fit, sigma0=5.0, kappa=0.35, sat=250.0):
    """Normalised residual of the fit2 model where each pixel's expected error is sqrt(sigma0^2 + (kappa*|grad|)^2)."""
    sig = fit["sigma2"]
    wb = cv2.GaussianBlur(win, (0, 0), sig) if sig > 0 else win
    gx = cv2.Sobel(wb, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(wb, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    grad = np.sqrt(gx * gx + gy * gy)
    valid = MASK & (t < sat) & (win < sat)
    if valid.sum() < 200:
        valid = MASK
    model = fit["gain2"] * wb + fit["offset2"]   # ramp ignored here (small)
    r = (t - model)[valid]
    e = np.sqrt(sigma0 ** 2 + (kappa * grad[valid]) ** 2)
    return float(np.sqrt(np.mean((r / e) ** 2)))


def forward_synth(img_pad, x, y, angle, scale, dx, dy, margin=24):
    """Re-synthesise the query from the image the way the organisers' generator does: one bicubic inverse-map warp of a
    larger ROI (cv2.warpAffine(roi, M, (32, 32), INTER_CUBIC | WARP_INVERSE_MAP, BORDER_REFLECT)). M maps query pixels
    to ROI coordinates; ours is the same map as warp_query's (query -> window), shifted by the ROI margin."""
    M = cv2.getRotationMatrix2D((15.5, 15.5), float(angle), float(scale))
    M[0, 2] += dx + margin
    M[1, 2] += dy + margin
    x = int(x) + PAD; y = int(y) + PAD
    H, W = img_pad.shape
    y0, y1, x0, x1 = y - 16 - margin, y + 16 + margin, x - 16 - margin, x + 16 + margin
    top, left = max(0, -y0), max(0, -x0); bottom, right = max(0, y1 - H), max(0, x1 - W)
    roi = img_pad[max(y0, 0):min(y1, H), max(x0, 0):min(x1, W)]
    if top or left or bottom or right:
        roi = cv2.copyMakeBorder(roi, top, bottom, left, right, cv2.BORDER_REFLECT)
    return cv2.warpAffine(roi, M, (32, 32), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)


def robust_fit(syn, q, gmin=0.7, gmax=1.4, omax=40.0, ramp_max=0.2, sigmas=(0.0, 0.5, 0.8, 1.2, 1.6, 2.0), sat=250.0, trim=3.0):
    """q ~ (g0 + g1 x + g2 y) * blur(syn) + o, bounded, fitted twice: impulse-noise pixels (|r| > trim * robust sigma)
    are dropped after the first pass. Returns dict(rms3, gain3, offset3, sigma3, ramp3, n_out)."""
    valid0 = MASK & (q < sat) & (syn < sat)
    if valid0.sum() < 200:
        valid0 = MASK
    best = None
    for sig in sigmas:
        sb = cv2.GaussianBlur(syn, (0, 0), sig) if sig > 0 else syn
        valid = valid0
        for it in range(2):
            tv = q[valid].astype(np.float64); w = sb[valid].astype(np.float64)
            X = _XN[valid].astype(np.float64); Y = _YN[valid].astype(np.float64)
            A = np.stack([w, w * X, w * Y, np.ones_like(w)], 1)
            try:
                g0, g1, g2, o = np.linalg.lstsq(A, tv, rcond=None)[0]
            except np.linalg.LinAlgError:
                break
            g0 = min(max(g0, gmin), gmax); g1 = min(max(g1, -ramp_max), ramp_max); g2 = min(max(g2, -ramp_max), ramp_max)
            gw = (g0 + g1 * X + g2 * Y) * w
            o = min(max(float((tv - gw).mean()), -omax), omax)
            r = tv - (gw + o)
            if it == 0:
                s_rob = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6
                keep = np.abs(r) <= trim * s_rob
                if keep.sum() < 150:
                    break
                v2 = valid.copy(); v2[valid] = keep; valid = v2
            else:
                rms = float(np.sqrt((r * r).mean()))
                if best is None or rms < best["rms3"]:
                    best = dict(rms3=rms, gain3=float(g0), offset3=float(o), sigma3=float(sig), ramp3=float(np.hypot(g1, g2)),
                                n_out=int(valid0.sum() - valid.sum()))
    return best or dict(rms3=99.0, gain3=1.0, offset3=0.0, sigma3=0.0, ramp3=0.0, n_out=0)


def weighted_fit(win, t, k=0.2, s0=5.0, sigmas=(0.0, 0.5, 0.8, 1.2, 1.6, 2.0), sat=250.0):
    """Same bounded photometric model as photometric_fit2 but as a weighted least squares with per-pixel variance
    s0^2 + k * intensity (read noise + shot noise, the organisers' noise model). Returns the normalised weighted RMS:
    about 1 for a true match when s0 matches the scene's query noise."""
    valid = MASK & (t < sat) & (win < sat)
    if valid.sum() < 200:
        valid = MASK
    tv = t[valid].astype(np.float64); X = _XN[valid].astype(np.float64); Y = _YN[valid].astype(np.float64)
    best = None
    for sig in sigmas:
        wb = cv2.GaussianBlur(win, (0, 0), sig) if sig > 0 else win
        w = wb[valid].astype(np.float64)
        wt = 1.0 / np.sqrt(s0 ** 2 + k * np.clip(w, 0, None))
        A = np.stack([w, w * X, w * Y, np.ones_like(w)], 1)
        try:
            g0, g1, g2, o = np.linalg.lstsq(A * wt[:, None], tv * wt, rcond=None)[0]
        except np.linalg.LinAlgError:
            continue
        g0 = min(max(g0, 0.7), 1.4); g1 = min(max(g1, -0.2), 0.2); g2 = min(max(g2, -0.2), 0.2)
        gw = (g0 + g1 * X + g2 * Y) * w
        o = min(max(float(((tv - gw) * wt ** 2).sum() / (wt ** 2).sum()), -40.0), 40.0)
        r = (tv - (gw + o)) * wt
        rms = float(np.sqrt((r * r).mean()))
        if best is None or rms < best:
            best = rms
    return best if best is not None else 99.0


def count_duplicates(img_raw_pad, x, y, thr=0.99):
    """Number of other places in the image whose 32x32 window is a near-exact copy of the window at (x,y)."""
    w = np.ascontiguousarray(window(img_raw_pad, x, y))
    if w.std() < 1e-3:
        return 0
    res = cv2.matchTemplate(img_raw_pad, w, cv2.TM_CCOEFF_NORMED)
    dil = cv2.dilate(res, KER11)
    ys, xs = np.nonzero((res == dil) & (res >= thr))
    return int(sum(1 for xx_, yy_ in zip(xs, ys) if abs(int(xx_) + 16 - PAD - x) + abs(int(yy_) + 16 - PAD - y) > 4))


def noise_sigma(a):
    """Robust pixel-noise estimate: MAD of the difference to a 3x3 median filter (scaled to sigma)."""
    a32 = a.astype(np.float32)
    d = (a32 - cv2.medianBlur(a32, 3))[MASK]
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / 0.85 + 1e-3)


def verify(img_raw_pad, img_hp_pad, q_raw, q_hp, x, y, angle, scale, dx, dy):
    """Verification features at a refined pose. (x,y) integer window position; the query centre lands at (x+dx, y+dy)."""
    w = window(img_raw_pad, x, y); wh = window(img_hp_pad, x, y)
    t = warp_query(q_raw, angle, scale, dx, dy); th = warp_query(q_hp, angle, scale, dx, dy)
    f = photometric_fit(w, t)
    f.update(photometric_fit2(w, t))
    fr = robust_fit(w, t, sigmas=(0.0, 0.5, 0.8, 1.2, 1.6, 2.0))     # same model as rms2 with impulse pixels trimmed
    f["rms2r"] = fr["rms3"]; f["nout2r"] = fr["n_out"]
    for s0 in (3.0, 4.5, 6.0, 7.5):                                   # shot+read noise weighted residual, per plausible read noise
        f[f"rmsw_{s0}"] = weighted_fit(w, t, k=0.2, s0=s0)
    f["rms_w"] = weighted_residual(w, t, f)
    # null model: the query explained by a smooth ramp only (no window). The fraction of the remaining energy that the
    # window explains is scale free and, unlike the residual, not dominated by noise for faint patches.
    tm = t[MASK].astype(np.float64); Xn = _XN[MASK].astype(np.float64); Yn = _YN[MASK].astype(np.float64)
    A0 = np.stack([np.ones_like(tm), Xn, Yn], 1)
    r0 = tm - A0 @ np.linalg.lstsq(A0, tm, rcond=None)[0]
    f["rms_null"] = float(np.sqrt((r0 * r0).mean()))
    f["explained"] = float(1.0 - (f["rms2"] ** 2) / max(f["rms_null"] ** 2, 1e-6))
    nq = noise_sigma(t); nw = noise_sigma(w)
    expected = float(np.sqrt(nq ** 2 + (f["gain"] * nw) ** 2 / (1.0 + 2.0 * f["sigma"] ** 2)))
    f["snr"] = float(np.sqrt(max(f["rms_null"] ** 2 - f["rms2"] ** 2, 0.0)) / max(np.sqrt(nq ** 2 + (0.6 * nw) ** 2), 1e-3))
    # forward model: synthesise the query from the image exactly like the generator and compare with the raw query
    syn = forward_synth(img_raw_pad, x, y, angle, scale, dx, dy)
    f.update(robust_fit(syn, q_raw))
    # the raw query is noise dominated; comparing both sides after the same small smoothing keeps the structure and
    # suppresses the noise (a matched-filter view), which is what the bilinear warp of rms2 did by accident
    for tag, sm in (("a", 0.8), ("b", 1.2)):
        qs = cv2.GaussianBlur(q_raw, (0, 0), sm); ss = cv2.GaussianBlur(syn, (0, 0), sm)
        fr = robust_fit(ss, qs, sigmas=(0.0, 0.4, 0.8, 1.2))
        f["rms4" + tag] = fr["rms3"]; f["nout4" + tag] = fr["n_out"]
    # whitened variant: the same bounded fit on the high-pass images, where the smooth unmodelled component is gone
    fh = photometric_fit2(wh, th)
    f["rms2_hp"] = fh["rms2"] if fh else f["rms2"]
    th_m = th[MASK].astype(np.float64); r0h = th_m - A0 @ np.linalg.lstsq(A0, th_m, rcond=None)[0]
    f["explained_hp"] = float(1.0 - (f["rms2_hp"] ** 2) / max(float((r0h * r0h).mean()), 1e-6))
    f.update(noise_q=nq, noise_w=nw, rms_ratio=f["rms"] / expected,
             ncc=masked_ncc(w, t), ncc_hp=masked_ncc(wh, th),
             mean_q=float(t[MASK].mean()), mean_w=float(w[MASK].mean()), std_q=float(t[MASK].std()), std_w=float(w[MASK].std()),
             sat_q=int((t[MASK] >= 250).sum()), sat_w=int((w[MASK] >= 250).sum()),
             x=int(round(x + dx)), y=int(round(y + dy)), angle=float(angle), scale=float(scale), dx=float(dx), dy=float(dy))
    return f


def reverify(img_raw_pad, img_hp_pad, q_raw_u8, c):
    """Recompute verification features of a cached candidate (fresh sub-pixel refinement from its stored pose)."""
    q_raw = q_raw_u8.astype(np.float32); q_hp = highpass(q_raw_u8)
    H, W = img_raw_pad.shape[0] - 2 * PAD, img_raw_pad.shape[1] - 2 * PAD
    x = min(max(int(c["x"]), 0), W - 1); y = min(max(int(c["y"]), 0), H - 1)
    a, s = float(c["angle"]), float(c["scale"])
    ncc0 = masked_ncc(window(img_raw_pad, x, y), warp_query(q_raw, a, s))
    ncc1, a1, s1, dx, dy = refine_continuous(img_raw_pad, q_raw, ncc0, a, s, x, y)
    f = verify(img_raw_pad, img_hp_pad, q_raw, q_hp, x, y, a1, s1, dx, dy)
    keep = {k: c[k] for k in ("coarse", "source", "ncc_disc") if k in c}
    f.update(keep)
    f["n_dup"] = -1
    return f


def localize_patch(img_raw_pad, img_hp_pad, q_raw_u8, K=25, n_refine=60, n_dup=5):
    """Full per-patch pipeline. Returns list of candidate dicts sorted by rms_ratio (best first)."""
    q_raw = q_raw_u8.astype(np.float32)
    q_hp = highpass(q_raw_u8)
    c_raw = coarse_candidates(img_raw_pad, q_raw, K=K, source="raw")
    c_hp = coarse_candidates(img_hp_pad, q_hp, K=K, source="hp")
    cands = merge_candidates([c_raw, c_hp])
    refined = []
    for (x, y, a, s, v, src) in cands:
        r = refine_discrete(img_raw_pad, q_raw, x, y, a)
        refined.append((r, v, src))
    refined.sort(key=lambda t: -t[0][0])
    out = []
    for (ncc0, a, s, x, y), v, src in refined[:n_refine]:
        ncc1, a1, s1, dx, dy = refine_continuous(img_raw_pad, q_raw, ncc0, a, s, x, y)
        f = verify(img_raw_pad, img_hp_pad, q_raw, q_hp, x, y, a1, s1, dx, dy)
        f.update(coarse=float(v), source=src, ncc_disc=float(ncc0))
        out.append(f)
    out.sort(key=lambda f: f["rms2"])
    for f in out[:n_dup]:
        f["n_dup"] = count_duplicates(img_raw_pad, f["x"], f["y"])
    for f in out[n_dup:]:
        f["n_dup"] = -1
    return out
