"""Scene-level orchestration with multiprocessing and caching."""
import os, pickle, time
import numpy as np, cv2
from multiprocessing import get_context
from . import localize as L
from .data import load_gray

_G = {}


def _init(image_path):
    cv2.setNumThreads(1)
    img = load_gray(image_path)
    _G["raw"] = L.pad(img.astype(np.float32))
    _G["hp"] = L.pad(L.highpass(img))


def _work(args):
    k, patch_path = args
    q = load_gray(patch_path)
    t = time.time()
    cands = L.localize_patch(_G["raw"], _G["hp"], q)
    return k, cands, time.time() - t


def localize_scene(scene, cache_dir, workers=8, force=False, log=print):
    """Returns {k: [candidate dicts]} for every patch of the scene; cached as pickle."""
    os.makedirs(cache_dir, exist_ok=True)
    cpath = os.path.join(cache_dir, f"{scene['id']}.pkl")
    if os.path.exists(cpath) and not force:
        with open(cpath, "rb") as f:
            return pickle.load(f)
    jobs = [(int(os.path.basename(p)[6:8]), p) for p in scene["patches"]]
    t0 = time.time()
    ctx = get_context("spawn")
    out = {}
    with ctx.Pool(workers, initializer=_init, initargs=(scene["image"],)) as pool:
        for k, cands, dt in pool.imap_unordered(_work, jobs):
            out[k] = cands
            if log:
                b = cands[0] if cands else None
                log(f"  {scene['id']} patch {k:02d}: {len(cands)} cands, best ({b['x']},{b['y']}) ncc={b['ncc']:.3f} rms_rel={b['rms_rel']:.3f} n_dup={b['n_dup']}  [{dt:.0f}s]" if b else f"  patch {k:02d}: no candidates")
    with open(cpath, "wb") as f:
        pickle.dump(out, f)
    if log:
        log(f"{scene['id']}: {len(jobs)} patches localised in {time.time() - t0:.0f}s")
    return out


def _work_reverify(args):
    k, patch_path, cands = args
    q = load_gray(patch_path)
    out = [L.reverify(_G["raw"], _G["hp"], q, c) for c in cands]
    out.sort(key=lambda f: f["rms2"])
    for f in out[:5]:
        f["n_dup"] = L.count_duplicates(_G["raw"], f["x"], f["y"])
    return k, out


def reverify_scene(scene, cache_dir, workers=8, log=print):
    """Recompute verification features for every cached candidate of the scene (cheap; no coarse search)."""
    cpath = os.path.join(cache_dir, f"{scene['id']}.pkl")
    with open(cpath, "rb") as f:
        cands = pickle.load(f)
    jobs = [(int(os.path.basename(p)[6:8]), p, cands.get(int(os.path.basename(p)[6:8]), [])) for p in scene["patches"]]
    t0 = time.time()
    ctx = get_context("spawn")
    out = {}
    with ctx.Pool(workers, initializer=_init, initargs=(scene["image"],)) as pool:
        for k, cl in pool.imap_unordered(_work_reverify, jobs):
            out[k] = cl
    with open(cpath, "wb") as f:
        pickle.dump(out, f)
    if log:
        log(f"{scene['id']}: re-verified {len(jobs)} patches in {time.time() - t0:.0f}s")
    return out
