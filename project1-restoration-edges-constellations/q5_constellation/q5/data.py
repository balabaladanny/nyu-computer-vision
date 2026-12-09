import os, glob, ast
import numpy as np, pandas as pd, cv2


def load_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def list_scenes(root):
    """Return list of scene dicts for train/ and validation/ folders under root."""
    scenes = []
    for split in ("train", "validation"):
        for d in sorted(glob.glob(os.path.join(root, split, "*"))):
            if not os.path.isdir(d):
                continue
            sid = os.path.basename(d)
            imgs = glob.glob(os.path.join(d, "*_image.png"))
            patches = sorted(glob.glob(os.path.join(d, "patches", "patch_*.png")))
            if not imgs or not patches:
                continue
            scenes.append(dict(id=sid, split=split, image=imgs[0], patches=patches))
    return scenes


def parse_gt(csv_path):
    """{scene_id: (dict k -> None | (x, y, m), constellation)}"""
    gt = pd.read_csv(csv_path)
    out = {}
    for _, row in gt.iterrows():
        n = int(row["n_patches"])
        d = {}
        for i in range(1, n + 1):
            v = str(row[f"patch_{i:02d}"]).strip()
            d[i] = None if v == "-1" else tuple(int(t) for t in ast.literal_eval(v))
        out[row["Id"]] = (d, str(row["constellation"]))
    return out


def write_submission(sample_csv, results, out_csv):
    """results: {scene_id: (dict k -> None | (x, y, m), name)}. Rewrites sample_submission keeping row/column order."""
    sub = pd.read_csv(sample_csv)
    for idx, row in sub.iterrows():
        sid = row["Id"]
        if sid not in results:
            continue
        d, name = results[sid]
        n = int(row["n_patches"])
        for k in range(1, n + 1):
            v = d.get(k)
            if v is None:
                sub.at[idx, f"patch_{k:02d}"] = "-1"
            else:
                x = min(max(int(v[0]), 0), 2999); y = min(max(int(v[1]), 0), 2999)     # centres must lie inside the image
                sub.at[idx, f"patch_{k:02d}"] = f"({x}, {y}, {int(v[2])})"
        sub.at[idx, "constellation"] = name
    sub.to_csv(out_csv, index=False)
    return sub
