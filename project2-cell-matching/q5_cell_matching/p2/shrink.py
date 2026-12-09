"""Sub-pixel shrinking of instance masks: per instance, Gaussian-blur the binary mask and keep pixels above t (> 0.5 shrinks).
Straight edges move only when t exceeds ~Phi(0.5/sigma); curved boundaries shrink earlier."""
import numpy as np, cv2
from scipy import ndimage as ndi


def shrink_labels(lab, sigma=0.8, t=0.65, min_keep=0.5):
    lab = np.asarray(lab).astype(np.int32); out = np.zeros_like(lab)
    objs = ndi.find_objects(lab)
    H, W = lab.shape
    for k, sl in enumerate(objs, start=1):
        if sl is None: continue
        y0, y1 = max(0, sl[0].start - 3), min(H, sl[0].stop + 3); x0, x1 = max(0, sl[1].start - 3), min(W, sl[1].stop + 3)
        m = (lab[y0:y1, x0:x1] == k).astype(np.float32)
        b = cv2.GaussianBlur(m, (0, 0), sigma)
        keep = (b > t) & (m > 0)
        if keep.sum() < min_keep * m.sum():      # never shrink an instance by more than half
            keep = m > 0
        sub = out[y0:y1, x0:x1]; sub[keep] = k
    return out
