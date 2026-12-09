import os, glob
import numpy as np, cv2


def extract_nodes(path):
    """Nodes of a pattern line-drawing: the filled dots survive a morphological opening that removes the thin lines."""
    rgba = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    alpha = rgba[..., 3] if rgba.ndim == 3 and rgba.shape[2] == 4 else (255 - cv2.cvtColor(rgba, cv2.COLOR_BGR2GRAY))
    mask = (alpha > 100).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dots = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(dots)
    pts = [cent[i] for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 6]
    return np.array(pts, dtype=np.float64).reshape(-1, 2)


def load_patterns(pattern_dir):
    out = {}
    for f in sorted(glob.glob(os.path.join(pattern_dir, "*_pattern.png"))):
        name = os.path.basename(f).replace("_pattern.png", "")
        out[name] = extract_nodes(f)
    return out
