"""Builds the Kaggle notebooks for Project 3 Q4 (penalty-kick prediction). Run: python build_q4.py

q4_extract.ipynb           GPU: last 0.6 s of every clip -> YOLO26x-pose -> kicker/keeper roles -> tracks -> crops -> V-JEPA 2 features
q4_train.ipynb             A (pose geometry + GBM), B1/B1b/B2 (V-JEPA 2 probes) with source-grouped CV
q4_finetune.ipynb          D: VideoMAE fine-tuned on the kicker + scene crops
q4_finetune_kicker.ipynb   D2: VideoMAE on the kicker crop (seeds 100+f); q4_finetune_kicker3.ipynb: D3 (seeds 200+f)
q4_fullvid.ipynb           E: VideoMAE on 16 frames spread over the whole clip
q4_pose.ipynb              F: skeletons (ROI-tracked boxes over 2 s + ViTPose) -> bidirectional GRU
q4_pose2.ipynb             F2/F2m: the same skeletons with camera motion removed (LK + RANSAC homography), one
                           orientation (F2) or mirror augmentation (F2m), the TA's motion features
q4_finetune_both.ipynb     D4: VideoMAE on kicker + keeper crops, one orientation, last 0.3 s on a 50 Hz grid
q4_stack.ipynb             stacks the available models (greedy forward selection), writes submission.csv
q4_diagnose.ipynb          CPU: where the best stack loses the kick (breakdowns, contact sheets, private/public twins)
"""
import copy
import nbformat as nbf


def notebook(cells, path, gpu=True):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}
    if gpu:
        nb.metadata.update({"accelerator": "GPU", "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True,
                                                              "isGpuEnabled": True}})
    nbf.write(nb, path)
    print("wrote", path, "with", len(cells), "cells")


# =============================================================================================== q4_extract
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Q4 · Step 1 — frames, players, crops and V-JEPA 2 features

For every clip (1,300 public + 900 private) this notebook

1. takes the **last 0.6 s** on a fixed 25 Hz grid (16 frames, end-aligned, so every clip ends at the same moment before contact),
2. runs **YOLO26x-pose** at 1920 px on those frames (boxes + 17 keypoints for every person),
3. learns which detection is the **kicker** and which is the **goalkeeper** from the public position clicks (a gradient-boosted scorer, out-of-fold by `source_id`, so validation never sees its own clicks),
4. tracks both players through the 16 frames,
5. cuts three 256×256 views per clip — **scene** (both players), **kicker**, **keeper** — and their mirror images,
6. encodes each view with **V-JEPA 2 ViT-L** (`facebook/vjepa2-vitl-fpc16-256-ssv2`) and stores the tokens.

Run it on Kaggle with the competition data attached, **GPU T4** and **Internet on**. In the editor (interactive session) it processes 44 clips as a smoke test; *Save Version → Save & Run All* processes every clip (about 1–1.5 h).
""")

code(r"""
import os, sys, glob, json, time, pickle, subprocess, warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, cv2, torch
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
warnings.filterwarnings("ignore")

RUN_TYPE = os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "")
SMOKE = os.environ.get("Q4_SMOKE", "1" if RUN_TYPE == "Interactive" else "0") == "1"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("q4_out")
os.makedirs(OUT, exist_ok=True)


def pip(*args):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], check=True)


try:
    import ultralytics
except ImportError:
    pip("--no-deps", "ultralytics==8.4.198")      # --no-deps keeps the image's numpy and torch
    import ultralytics
probe = subprocess.run([sys.executable, "-c", "from transformers import VJEPA2ForVideoClassification"], capture_output=True)
if probe.returncode != 0:                          # V-JEPA 2 needs transformers >= 4.53
    pip("-U", "transformers>=4.53,<5")
import transformers
from transformers import VJEPA2ForVideoClassification
from ultralytics import YOLO

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"mode {'SMOKE (44 clips)' if SMOKE else 'FULL'} | torch {torch.__version__} | ultralytics {ultralytics.__version__} | "
      f"transformers {transformers.__version__} | numpy {np.__version__} | {DEVICE}"
      + (f" ({torch.cuda.get_device_name(0)})" if DEVICE == "cuda" else ""))
""")

md(r"""
## 1. Data
""")

code(r"""
def find_one(names, roots=("/kaggle/input", "/content", ".")):
    for root in roots:
        for name in names:
            hits = sorted(glob.glob(os.path.join(root, "**", name), recursive=True), key=len)
            if hits:
                return hits[0]
    raise FileNotFoundError(names)


gt = pd.read_csv(find_one(["train_ground_truth.csv", "public_ground_truth.csv"]))
pm = pd.read_csv(find_one(["private_metadata.csv"]))
ck = pd.read_csv(find_one(["public_position_clicks.csv"]))
PUB_DIR = os.path.dirname(find_one([gt["clip"].iloc[0]]))
PRIV_DIR = os.path.dirname(find_one([pm["clip"].iloc[0]]))
clips = pd.concat([gt.assign(split="public", path=PUB_DIR + "/" + gt["clip"]),
                   pm.assign(split="private", path=PRIV_DIR + "/" + pm["clip"])], ignore_index=True)
clips = clips.merge(ck, on="clip", how="left")
if SMOKE:
    clips = pd.concat([clips[clips.split.eq("public") & clips.kicker_x_norm.notna()].head(40),
                       clips[clips.split.eq("private")].head(4)], ignore_index=True)
N = len(clips)
print(f"{N} clips ({clips.split.eq('public').sum()} public, {clips.split.eq('private').sum()} private) | "
      f"public videos in {PUB_DIR} | private videos in {PRIV_DIR}")
""")

md(r"""
## 2. The last 0.6 s of each clip

Clips run at 25–60 fps, so frames are picked by **time**: 16 grid points 0.04 s apart, ending at the clip's last frame (the last moment before contact a model may see). Each grid point takes the nearest frame; clips shorter than 0.6 s repeat their first frame. The position clicks were made 0.25 s before contact, about 0.23 s before the last frame, which is grid frame `A_IDX = 9`.
""")

code(r"""
T, DT = 16, 0.04
A_IDX = T - 1 - int(round(0.23 / DT))


def read_tail(path, fps_meta):
    # Decode a clip, keep only the frames the 16-frame grid needs. Returns frames (BGR), grid info and clip stats.
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or fps_meta
    buf = deque(maxlen=int(np.ceil(0.75 * max(fps, fps_meta, 25))) + 4)
    ts, n = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        buf.append((n, f))
        n += 1
    cap.release()
    if n == 0:
        blank = np.zeros((360, 640, 3), np.uint8)
        return [blank] * T, dict(n_frames=0, duration=0.0, W=640, H=360, grid=np.zeros(T), valid=np.zeros(T, bool),
                                 idx=np.zeros(T, int))
    ts = np.asarray(ts)
    if n < 2 or not np.all(np.diff(ts) > 0):        # unreliable timestamps: fall back to the frame rate
        ts = np.arange(n) / fps_meta
    ts = ts - ts[0]                                 # seconds from the clip's first frame, like the click times
    grid = ts[-1] - DT * np.arange(T)[::-1]
    idx = np.maximum(np.abs(ts[None, :] - grid[:, None]).argmin(1), buf[0][0])
    frames = [buf[j - buf[0][0]][1] for j in idx]
    H, W = frames[0].shape[:2]
    return frames, dict(n_frames=n, duration=float(ts[-1] - ts[0]), W=W, H=H, grid=grid,
                        valid=grid >= ts[0] - DT / 2, idx=idx)


def prefetch(fn, items, depth=6, workers=4):
    # Run fn over items in background threads, at most `depth` results ahead of the consumer.
    with ThreadPoolExecutor(workers) as ex:
        it, q = iter(items), deque()
        for x in it:
            q.append(ex.submit(fn, x))
            if len(q) >= depth:
                break
        while q:
            yield q.popleft().result()
            nxt = next(it, None)
            if nxt is not None:
                q.append(ex.submit(fn, nxt))


def load(i):
    r = clips.iloc[i]
    frames, meta = read_tail(r.path, float(r.fps))
    return i, frames, meta
""")

md(r"""
## 3. Pass 1 — every person in every grid frame (YOLO26x-pose)

Most clips are wide broadcast shots: the kicker is ~40–50 px tall in a 720p frame and the goalkeeper less. So the frames are upscaled to 1920 px for the detector, the confidence threshold is low (0.05), and YOLO26x-pose is used (better on small objects; YOLO11x-pose if it cannot be downloaded). Both T4 GPUs work in parallel, each on half of the clips. For each detection we also keep the median Lab colour of its torso: goalkeepers wear a kit that differs from everyone else on the pitch.
""")

code(r"""
NGPU = max(torch.cuda.device_count(), 1) if DEVICE == "cuda" else 1
PRED = dict(imgsz=1920, conf=0.05, iou=0.6, max_det=60, verbose=False)


for POSE_W in ("yolo26x-pose.pt", "yolo11x-pose.pt"):   # download once here, before the GPU threads start
    try:
        YOLO(POSE_W)
        break
    except Exception as e:
        print(f"{POSE_W} unavailable ({type(e).__name__}), trying the next model")
print("pose model:", POSE_W)


def load_pose(dev):
    model = YOLO(POSE_W)
    kw = dict(PRED, device=dev if DEVICE == "cuda" else "cpu")
    if DEVICE == "cuda":
        try:
            model.predict(np.zeros((320, 320, 3), np.uint8), quantize=16, **kw)
            kw["quantize"] = 16                   # fp16 inference (ultralytics 8.4)
        except Exception:
            kw["half"] = True
    return model, kw


def torso_color(frame, box):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    patch = frame[int(max(y0 + .15 * h, 0)):int(max(y0 + .45 * h, 1)), int(max(x0 + .3 * w, 0)):int(max(x0 + .7 * w, 1))]
    if patch.size == 0:
        return np.zeros(3, np.float32)
    return np.median(cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3), 0).astype(np.float32) / 255


def detect(model, kw, frames):
    out = []
    for f, r in zip(frames, model.predict(frames, **kw)):
        if r.boxes is None or len(r.boxes) == 0:
            out.append(dict(boxes=np.zeros((0, 4), np.float32), conf=np.zeros(0, np.float32),
                            kp=np.zeros((0, 17, 3), np.float32), col=np.zeros((0, 3), np.float32)))
            continue
        b = r.boxes.xyxy.cpu().numpy().astype(np.float32)
        kp = (r.keypoints.data.cpu().numpy().astype(np.float32) if r.keypoints is not None
              else np.zeros((len(b), 17, 3), np.float32))
        out.append(dict(boxes=b, conf=r.boxes.conf.cpu().numpy().astype(np.float32), kp=kp,
                        col=np.stack([torso_color(f, bb) for bb in b])))
    return out


def on_gpus(work):
    # Run work(gpu, clip_indices) on every GPU in parallel, each on an interleaved share of the clips.
    with ThreadPoolExecutor(NGPU) as ex:
        for fut in [ex.submit(work, g, list(range(g, N, NGPU))) for g in range(NGPU)]:
            fut.result()


def progress(name, done, t0):
    el = time.time() - t0
    print(f"{name}: {done}/{N} clips, {el / 60:.1f} min, ETA {el / done * (N - done) / 60:.1f} min", flush=True)


def empty_dets():
    return [dict(boxes=np.zeros((0, 4), np.float32), conf=np.zeros(0, np.float32), kp=np.zeros((0, 17, 3), np.float32),
                 col=np.zeros((0, 3), np.float32)) for _ in range(T)]


# A previous run's checkpoint (q4_tracks.pkl attached as input) skips passes 1 and the role/track steps.
RESUMED, FAILED = False, []
for path in sorted(glob.glob("/kaggle/input/**/q4_tracks.pkl", recursive=True)):
    with open(path, "rb") as fh:
        prev = pickle.load(fh)
    if not SMOKE and prev.get("clips") == list(clips["clip"]):
        DETS, META, TRACKS = prev["dets"], prev["meta"], prev["tracks"]
        hits = np.array(prev["role_hits"], float)
        RESUMED = True
        print("resumed detections, roles and tracks from", path)
        break

if not RESUMED:
    MODELS = [load_pose(g) for g in range(NGPU)]     # loaded here, one after the other: loading is not thread-safe
    DETS, META = [None] * N, [None] * N

    def pass1(g, idx):
        model, kw = MODELS[g]
        t0 = time.time()
        for k, (i, frames, meta) in enumerate(prefetch(load, idx, workers=2)):
            try:
                DETS[i] = detect(model, kw, frames)
            except Exception as e:                  # one bad clip must not stop the run
                FAILED.append((clips["clip"].iloc[i], "pass 1", repr(e)))
                DETS[i] = empty_dets()
            META[i] = meta
            if g == 0 and ((k + 1) % 100 == 0 or k + 1 == len(idx)):
                progress("pass 1", min((k + 1) * NGPU, N), t0)

    on_gpus(pass1)
    del MODELS
print("detections per grid frame: median", np.median([len(d["boxes"]) for D in DETS for d in D]), "| failures:", FAILED)
""")

md(r"""
## 4. Who is the kicker, who is the goalkeeper?

The 879 clicked public clips label one detection as kicker and one as keeper on the click frame. A per-detection scorer (gradient boosting on position, size, rank, pose, motion and kit colour) learns to recognise each role. Public clips get **out-of-fold** roles (5 folds grouped by `source_id`), private clips use the scorer trained on all clicks. On each clip the pair (kicker, keeper) with the highest joint score on grid frames 7–11 is picked (a player missed by the detector in one frame is usually found in a neighbour).
""")

code(r"""
NF = 26


def det_feats(D, t, W, H):
    d = D[t]
    b = d["boxes"]
    n = len(b)
    if n == 0:
        return np.zeros((0, NF), np.float32)
    cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
    w, h = b[:, 2] - b[:, 0], np.maximum(b[:, 3] - b[:, 1], 1)
    c = np.stack([cx, cy], 1)
    kp = d["kp"]

    def shift(t2):                                  # displacement to the nearest detection in grid frame t2, in heights
        if not 0 <= t2 < T or len(D[t2]["boxes"]) == 0:
            return np.full((n, 2), np.nan)
        b2 = D[t2]["boxes"]
        c2 = np.stack([(b2[:, 0] + b2[:, 2]) / 2, (b2[:, 1] + b2[:, 3]) / 2], 1)
        dist = np.linalg.norm(c[:, None] - c2[None], axis=2)
        j = dist.argmin(1)
        s = (c2[j] - c) / h[:, None]
        s[dist[np.arange(n), j] > 1.5 * h] = np.nan
        return s

    back, fwd = shift(t - 2), shift(t + 2)
    vel = np.where(np.isnan(back), fwd, np.where(np.isnan(fwd), -back, (fwd - back) / 2))
    order_h = np.argsort(np.argsort(-h))
    order_x = np.argsort(np.argsort(cx))
    dmat = np.linalg.norm(c[:, None] - c[None], axis=2) + np.eye(n) * 1e9
    near = dmat.min(1) / h if n > 1 else np.full(n, 5.0)
    col = d["col"]
    col_med = np.median(col, 0)
    others = lambda a: (a.sum() - a) / max(n - 1, 1)
    conf_k = kp[:, :, 2]
    feats = np.stack([
        cx / W, cy / H, h / H, w / h, d["conf"], h / h.max(), order_h / max(n - 1, 1), np.full(n, n),
        order_x / max(n - 1, 1), np.abs(cx / W - .5), np.minimum(near, 5.0), conf_k.mean(1),
        np.abs(kp[:, 15, 0] - kp[:, 16, 0]) / h, np.abs(kp[:, 9, 0] - kp[:, 10, 0]) / h,
        ((kp[:, 9, 1] + kp[:, 10, 1]) - (kp[:, 5, 1] + kp[:, 6, 1])) / 2 / h,
        vel[:, 0], vel[:, 1], np.linalg.norm(vel, axis=1),
        col[:, 0], col[:, 1], col[:, 2], np.linalg.norm(col - col_med, axis=1),
        (cx - others(cx)) / W, (cy - others(cy)) / H, (cy + h / 2) / H, (h - others(h)) / H], 1)
    return feats.astype(np.float32)


def match_click(b, x, y):
    if len(b) == 0:
        return None
    c = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)
    h = np.maximum(b[:, 3] - b[:, 1], 1)
    dist = np.hypot(c[:, 0] - x, c[:, 1] - y) / h
    inside = (b[:, 0] <= x) & (x <= b[:, 2]) & (b[:, 1] <= y) & (y <= b[:, 3])
    if inside.any():
        j = np.where(inside)[0]
        return int(j[dist[j].argmin()])
    j = int(dist.argmin())
    return j if dist[j] <= 0.75 else None


def anchor_of(D, a=A_IDX):                          # grid frame nearest to `a` that has detections
    for t in sorted(range(T), key=lambda t: (abs(t - a), t)):
        if len(D[t]["boxes"]):
            return t
    return a


def click_dist(b, x, y):                            # distance from a click to the nearest box centre, in box heights
    if len(b) == 0:
        return np.nan
    c = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)
    return float((np.hypot(c[:, 0] - x, c[:, 1] - y) / np.maximum(b[:, 3] - b[:, 1], 1)).min())


def fit_roles(sel):
    X = np.concatenate([r[2] for r in sel])
    models = []
    for col in (3, 4):
        y = np.concatenate([r[col] for r in sel])
        models.append(HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                                                     min_samples_leaf=10, l2_regularization=1.0, random_state=0).fit(X, y))
    return models


def pick(models, D, t, W, H):
    X = det_feats(D, t, W, H)
    if len(X) == 0:
        return None, None, 0.0, 0.0
    pk, pg = (mdl.predict_proba(X)[:, 1] for mdl in models)
    if len(X) == 1:
        return (0, None, pk[0], 0.0) if pk[0] >= pg[0] else (None, 0, 0.0, pg[0])
    s = np.log(pk + 1e-6)[:, None] + np.log(pg + 1e-6)[None, :]
    np.fill_diagonal(s, -np.inf)
    jk, jg = np.unravel_index(s.argmax(), s.shape)
    return int(jk), int(jg), float(pk[jk]), float(pg[jg])


def pick_best(models, D, W, H, radius=2):
    # The (kicker, keeper) pair with the best joint score on grid frames A_IDX - 2 ... A_IDX + 2.
    best = None
    for t in range(max(A_IDX - radius, 0), min(A_IDX + radius + 1, T)):
        jk, jg, pk, pg = pick(models, D, t, W, H)
        s = np.log(pk + 1e-6) + np.log(pg + 1e-6)
        if (jk is not None or jg is not None) and (best is None or s > best[0]):
            best = (s, t, jk, jg, pk, pg)
    if best is None:
        a = anchor_of(D)
        return (a,) + pick(models, D, a, W, H)
    return best[1:]


def assign_roles():
    pub = clips.split.eq("public").values
    src = clips.source_id.values
    fold = np.full(N, -1)
    pub_idx = np.where(pub)[0]
    for f, (_, va) in enumerate(GroupKFold(n_splits=min(5, len(np.unique(src[pub_idx])))).split(pub_idx, groups=src[pub_idx])):
        fold[pub_idx[va]] = f
    rows, diag = [], []                             # training rows: detections on the click frame of clicked clips
    for i in pub_idx:
        r = clips.iloc[i]
        if np.isnan(r.kicker_x_norm):
            continue
        m, D = META[i], DETS[i]
        a0 = int(np.abs(m["grid"] - r.kicker_click_time_seconds).argmin())
        kx, ky = r.kicker_x_norm * m["W"], r.kicker_y_norm * m["H"]
        gx, gy = r.keeper_x_norm * m["W"], r.keeper_y_norm * m["H"]
        for a in [t for t in (a0, a0 - 1, a0 + 1) if 0 <= t < T]:   # the click frame, or a neighbour if a player was missed
            b = D[a]["boxes"]
            jk, jg = match_click(b, kx, ky), match_click(b, gx, gy)
            if jk is not None and jg is not None and jk != jg:
                break
        diag.append(dict(clip=r["clip"], frame=a, dt=round(float(m["grid"][a] - r.kicker_click_time_seconds), 3),
                         last=round(float(m["grid"][-1]), 2), click=r.kicker_click_time_seconds, dets=len(b), kicker=jk,
                         keeper=jg, d_kicker=round(click_dist(b, kx, ky), 2), d_keeper=round(click_dist(b, gx, gy), 2)))
        if jk is None or jg is None or jk == jg:
            continue
        rows.append((i, a, det_feats(D, a, m["W"], m["H"]), np.arange(len(b)) == jk, np.arange(len(b)) == jg))
    diag = pd.DataFrame(diag)
    print(f"role training clips: {len(rows)} of {len(diag)} clicked | kicker click matched {diag.kicker.notna().mean():.1%}, "
          f"keeper {diag.keeper.notna().mean():.1%} | |grid - click| median {diag.dt.abs().median():.3f} s")
    if SMOKE:
        display(diag.head(20))

    role, hits = [None] * N, []
    row_of = {r[0]: r for r in rows}
    for f in sorted(set(fold[pub_idx])):
        models = fit_roles([r for r in rows if fold[r[0]] != f])
        for i in pub_idx[fold[pub_idx] == f]:
            m = META[i]
            role[i] = pick_best(models, DETS[i], m["W"], m["H"])
            if i in row_of:                         # out-of-fold check on the click frame itself
                _, ac, _, yk, yg = row_of[i]
                jk, jg, _, _ = pick(models, DETS[i], ac, m["W"], m["H"])
                hits.append((jk is not None and yk[jk], jg is not None and yg[jg]))
    full = fit_roles(rows)
    for i in np.where(~pub)[0]:
        m = META[i]
        role[i] = pick_best(full, DETS[i], m["W"], m["H"])
    return role, np.array(hits, float)


if not RESUMED:
    ROLE, hits = assign_roles()
print(f"out-of-fold role accuracy on clicked clips: kicker {hits[:, 0].mean():.3f}, keeper {hits[:, 1].mean():.3f}")
""")

md(r"""
## 5. Tracks

From grid frame 9 each player is followed forwards and backwards to the detection whose centre is closest (in units of the player's height, with a small penalty for a change of size). A player may move at most 0.45 heights per grid step; if nothing is close enough the frame stays empty rather than jumping to someone else. Empty frames are filled by linear interpolation for cropping.
""")

code(r"""
def follow(D, anchor, seed, max_step=0.45, max_jump=1.5):
    track = [None] * T
    if seed is None:
        return track
    track[anchor] = seed
    for step in (1, -1):
        pb, last, t = D[anchor]["boxes"][seed], anchor, anchor + step
        while 0 <= t < T:
            b = D[t]["boxes"]
            if len(b):
                h = max(pb[3] - pb[1], 8.0)
                pc = np.array([(pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2])
                c = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)
                dist = np.linalg.norm(c - pc, axis=1) / h
                j = int((dist + 0.5 * np.abs(np.log(np.maximum(b[:, 3] - b[:, 1], 1) / h))).argmin())
                if dist[j] <= min(max_step * abs(t - last), max_jump):
                    track[t], pb, last = j, b[j], t
            t += step
    return track


def boxes_of(D, track):                             # (T, 4) boxes with gaps interpolated, or None
    B = np.full((T, 4), np.nan)
    for t, j in enumerate(track):
        if j is not None:
            B[t] = D[t]["boxes"][j]
    ok = np.isfinite(B[:, 0])
    if not ok.any():
        return None
    for k in range(4):
        B[:, k] = np.interp(np.arange(T), np.where(ok)[0], B[ok, k])
    return B


if not RESUMED:
    TRACKS = []
    for i in range(N):
        a, jk, jg, pk, pg = ROLE[i]
        TRACKS.append(dict(anchor=a, kicker=follow(DETS[i], a, jk), keeper=follow(DETS[i], a, jg), pk=pk, pg=pg))
cov = lambda role: np.mean([np.mean([j is not None for j in tr[role]]) for tr in TRACKS])
print(f"frames with a kicker box: {cov('kicker'):.1%}, with a keeper box: {cov('keeper'):.1%}")


def save_tracks():                                  # checkpoint: a later run can resume from here (see section 3)
    with open(f"{OUT}/q4_tracks.pkl", "wb") as fh:
        pickle.dump(dict(dets=DETS, meta=META, tracks=TRACKS, T=T, DT=DT, A_IDX=A_IDX, clips=list(clips["clip"]),
                         role_hits=hits.tolist(), role_oof_acc=hits.mean(0).tolist()), fh)


save_tracks()
""")

md(r"""
## 6. Pass 2 — three views per clip and V-JEPA 2 features

* **kicker**: a square 2.2× the kicker's height that follows him (feet and ball included),
* **keeper**: a square 2.6× the keeper's height that follows the keeper,
* **scene**: one fixed square around both players over the whole window (it keeps the camera's own motion).

Each view (16 × 256 × 256) and its mirror image go through the frozen V-JEPA 2 ViT-L encoder. We keep its 8 × 16 × 16 output tokens pooled to 8 × 2 × 2 (32 tokens of 1,024 dims), the SSv2-trained attentive-pool vector and the 174 SSv2 logits. Mirroring swaps left and right, which the training notebook uses as data augmentation.
""")

code(r"""
S = 256


def crop_sq(frame, cx, cy, side):
    side = int(round(side))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    H, W = frame.shape[:2]
    canvas = np.zeros((side, side, 3), np.uint8)
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + side, W), min(y0 + side, H)
    if xb > xa and yb > ya:
        canvas[ya - y0:yb - y0, xa - x0:xb - x0] = frame[ya:yb, xa:xb]
    return cv2.resize(canvas, (S, S), interpolation=cv2.INTER_AREA if side > S else cv2.INTER_CUBIC)


def smooth(a, k=5):
    p = k // 2
    ap = np.pad(a, ((p, p), (0, 0)), mode="edge")
    return np.stack([np.convolve(ap[:, j], np.ones(k) / k, mode="valid") for j in range(a.shape[1])], 1)


def views(frames, kb, gb, W, H):
    # (3, T, S, S, 3) RGB uint8: scene, kicker, keeper
    lim = min(W, H)
    if kb is not None:
        kh = kb[:, 3] - kb[:, 1]
        kc = smooth(np.stack([(kb[:, 0] + kb[:, 2]) / 2, (kb[:, 1] + kb[:, 3]) / 2 + 0.1 * kh], 1))
        ks = float(np.clip(2.2 * np.median(kh), 96, lim))
    else:
        kc, ks = np.tile([W * .5, H * .5], (T, 1)), float(lim)
    if gb is not None:
        gc = smooth(np.stack([(gb[:, 0] + gb[:, 2]) / 2, (gb[:, 1] + gb[:, 3]) / 2], 1))
        gs = float(np.clip(2.6 * np.median(gb[:, 3] - gb[:, 1]), 96, lim))
    else:
        gc, gs = np.tile([W * .5, H * .5], (T, 1)), float(lim)
    both = [b for b in (kb, gb) if b is not None]
    if both:
        allb = np.concatenate(both)
        m = 0.6 * (allb[:, 3] - allb[:, 1]).max()
        x0, y0, x1, y1 = allb[:, 0].min() - m, allb[:, 1].min() - m, allb[:, 2].max() + m, allb[:, 3].max() + m
        ss, sc = float(np.clip(max(x1 - x0, y1 - y0), 128, max(W, H))), ((x0 + x1) / 2, (y0 + y1) / 2)
    else:
        ss, sc = float(max(W, H)), (W / 2, H / 2)
    out = np.zeros((3, T, S, S, 3), np.uint8)
    for t, f in enumerate(frames):
        out[0, t] = crop_sq(f, sc[0], sc[1], ss)
        out[1, t] = crop_sq(f, kc[t, 0], kc[t, 1], ks)
        out[2, t] = crop_sq(f, gc[t, 0], gc[t, 1], gs)
    return out[..., ::-1]


torch.cuda.empty_cache()
VJ_ID = "facebook/vjepa2-vitl-fpc16-256-ssv2"
VJ_DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32


def load_vjepa(dev):
    try:                                            # transformers 5 renamed torch_dtype to dtype
        vj = VJEPA2ForVideoClassification.from_pretrained(VJ_ID, dtype=VJ_DTYPE, attn_implementation="sdpa")
    except TypeError:
        vj = VJEPA2ForVideoClassification.from_pretrained(VJ_ID, torch_dtype=VJ_DTYPE, attn_implementation="sdpa")
    return vj.to(device=dev, dtype=VJ_DTYPE).eval()      # every parameter in one dtype


@torch.no_grad()
def encode(vj, v):                                  # v: (B, T, S, S, 3) uint8 RGB
    dev = next(vj.parameters()).device
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 1, 3, 1, 1)
    x = torch.from_numpy(np.ascontiguousarray(v)).to(dev).permute(0, 1, 4, 2, 3).float().div_(255)
    x = ((x - mean) / std).to(VJ_DTYPE)
    h = vj.vjepa2(pixel_values_videos=x, skip_predictor=True).last_hidden_state
    pooled = vj.pooler(h.to(next(vj.pooler.parameters()).dtype))
    pooled = pooled[:, 0] if pooled.dim() == 3 else pooled
    logits = vj.classifier(pooled)
    B, L, C = h.shape
    g = int(round((L / (T // 2)) ** 0.5))
    tok = h.reshape(B, T // 2, 2, g // 2, 2, g // 2, C).float().mean((3, 5)).flatten(1, 3)
    return tok.half().cpu().numpy(), pooled.half().cpu().numpy(), logits.float().cpu().numpy()


# Loaded here, one after the other: from_pretrained switches torch's process-wide default dtype while it builds the
# model, so two threads loading at once can leave float32 layers in a float16 model.
VJS = [load_vjepa(f"cuda:{g}" if DEVICE == "cuda" else "cpu") for g in range(NGPU)]
TOK = np.zeros((N, 6, 32, 1024), np.float16)
POOL = np.zeros((N, 6, 1024), np.float16)
LOGIT = np.zeros((N, 6, 174), np.float32)
CROPS = [None] * N


def pass2(g, idx):
    vj = VJS[g]
    t0 = time.time()
    for k, (i, frames, meta) in enumerate(prefetch(load, idx, workers=2)):
        try:
            kb, gb = boxes_of(DETS[i], TRACKS[i]["kicker"]), boxes_of(DETS[i], TRACKS[i]["keeper"])
            v = views(frames, kb, gb, meta["W"], meta["H"])
            TOK[i], POOL[i], LOGIT[i] = encode(vj, np.concatenate([v, v[:, :, :, ::-1]]))
            CROPS[i] = [[cv2.imencode(".jpg", np.ascontiguousarray(im[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
                         .tobytes() for im in view] for view in v]
        except Exception as e:                      # one bad clip must not stop the run
            FAILED.append((clips["clip"].iloc[i], "pass 2", repr(e)))
            blank = cv2.imencode(".jpg", np.zeros((S, S, 3), np.uint8))[1].tobytes()
            CROPS[i] = [[blank] * T for _ in range(3)]
        if g == 0 and ((k + 1) % 100 == 0 or k + 1 == len(idx)):
            progress("pass 2", min((k + 1) * NGPU, N), t0)


on_gpus(pass2)
print("failures:", len(FAILED), FAILED[:5])
""")

md(r"""
## 7. Save and check
""")

code(r"""
meta_cols = pd.DataFrame([dict(n_frames=m["n_frames"], duration=m["duration"], W=m["W"], H=m["H"],
                               n_valid=int(m["valid"].sum())) for m in META])
keep = [c for c in ["clip", "split", "source_id", "preferred_foot", "gender", "resolution", "fps", "kick_direction",
                    "goalkeeper_direction", "goal_outcome", "outcome_detail"] if c in clips]
table = pd.concat([clips[keep].reset_index(drop=True), meta_cols,
                   pd.DataFrame([dict(anchor=t["anchor"], pk=t["pk"], pg=t["pg"],
                                      kicker_frames=sum(j is not None for j in t["kicker"]),
                                      keeper_frames=sum(j is not None for j in t["keeper"])) for t in TRACKS])], axis=1)
table.to_csv(f"{OUT}/q4_clips.csv", index=False)
save_tracks()
with open(f"{OUT}/q4_crops.pkl", "wb") as fh:
    pickle.dump(CROPS, fh)
np.save(f"{OUT}/vj_tok.npy", TOK)
np.save(f"{OUT}/vj_pool.npy", POOL)
np.save(f"{OUT}/vj_logits.npy", LOGIT)
for fn in glob.glob(f"{OUT}/*.pt"):
    os.remove(fn)
for fn in sorted(os.listdir(OUT)):
    print(f"{fn:20s} {os.path.getsize(os.path.join(OUT, fn)) / 1e6:9.1f} MB")

show = [i for i in range(N) if clips.split.iloc[i] == "public"][:6]
fig, axes = plt.subplots(len(show), 3, figsize=(9, 3 * len(show)), squeeze=False)
for row, i in zip(axes, show):
    for ax, view, name in zip(row, CROPS[i], ["scene", "kicker", "keeper"]):
        ax.imshow(cv2.imdecode(np.frombuffer(view[-1], np.uint8), cv2.IMREAD_COLOR)[..., ::-1])
        ax.set_title(f"{clips['clip'].iloc[i]} {name}", fontsize=8)
        ax.axis("off")
plt.tight_layout()
plt.savefig(f"{OUT}/q4_views.png", dpi=80)
plt.show()
""")

notebook(cells, "q4_extract.ipynb")


# =============================================================================================== q4_train
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Q4 · Step 2 — models, source-grouped validation and the submission

Inputs: the output of **q4_extract** (add it with *Add Input → Your Work*).

* **Majority / educated guess** — the bars: always `left`, and the kicker's natural side (`left` for right-footers) for both targets.
* **Plan A** — pose geometry: keeper shift and lean along the kicker's left/right axis, kicker run-up, body and foot orientation, preferred foot → gradient boosting.
* **Plan B1** — logistic regression on the SSv2 attentive-pool vectors and logits of the three V-JEPA 2 views.
* **Plan B1b** — the same linear model on the raw encoder tokens: each view's mean token and its motion over the window.
* **Plan B2** — a small attention probe on the 3 × 32 V-JEPA 2 tokens, trained with mirror augmentation (mirrored clip, swapped labels and foot).
* **Plan C** — stacking: a logistic regression on the out-of-fold probabilities of A, B1 and B2, per target, with a fallback to the educated guess for any target where it does not win in validation.

Every number below is out-of-fold over 5 folds grouped by `source_id`: no shootout is ever in both training and validation. Score = 0.7 × kick accuracy + 0.3 × keeper accuracy (the metric since the update; the old 0.6 / 0.25 / 0.15 score is shown too, with `goal` predicted for every clip).
""")

code(r"""
import os, glob, json, pickle, time, warnings
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
warnings.filterwarnings("ignore")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("q4_out")
os.makedirs(OUT, exist_ok=True)


def find_one(name, roots=("/kaggle/input", "/kaggle/working", "/content", ".")):
    for root in roots:
        hits = sorted(glob.glob(os.path.join(root, "**", name), recursive=True), key=len)
        if hits:
            return hits[0]
    raise FileNotFoundError(name)


C = pd.read_csv(find_one("q4_clips.csv"))
with open(find_one("q4_tracks.pkl"), "rb") as fh:
    TR = pickle.load(fh)
TOK = np.load(find_one("vj_tok.npy"))
POOL = np.load(find_one("vj_pool.npy")).astype(np.float32)
LOGIT = np.load(find_one("vj_logits.npy")).astype(np.float32)
T, A_IDX = TR["T"], TR["A_IDX"]
N = len(C)
KICK, GK = ["left", "middle", "right"], ["left", "stands in the middle", "right"]
FLIP = np.array([2, 1, 0])                           # a mirror image swaps left and right
pub = C["split"].eq("public").values
P, Q = np.where(pub)[0], np.where(~pub)[0]
yk = C["kick_direction"].map({k: i for i, k in enumerate(KICK)}).values
yg = C["goalkeeper_direction"].map({k: i for i, k in enumerate(GK)}).values
foot = np.where(C["preferred_foot"].eq("right"), 1.0, -1.0)
print(f"{len(P)} public, {len(Q)} private clips | device {DEVICE} | role accuracy (out-of-fold) {TR.get('role_oof_acc')}")
""")

md(r"""
## 1. Folds and the bars to beat
""")

code(r"""
def make_folds(seed=0, k=5):
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    return [(P[a], P[b]) for a, b in sgkf.split(P, yk[P], C["source_id"].values[P])]


FOLDS = make_folds(0)
GOAL_ACC = (C["goal_outcome"].values[P] == "goal").mean()


def evaluate(pk, pg, idx=P):
    ak, ag = (pk[idx].argmax(1) == yk[idx]).mean(), (pg[idx].argmax(1) == yg[idx]).mean()
    return dict(kick=ak, keeper=ag, score=0.7 * ak + 0.3 * ag, old_score=0.6 * ak + 0.25 * ag + 0.15 * GOAL_ACC)


def onehot(lbl):
    o = np.zeros((N, 3))
    o[np.arange(N), lbl] = 1
    return o


natural = np.where(foot > 0, 0, 2)                  # right-footers: kicker's left
RESULTS = {"majority (left, left)": (onehot(np.zeros(N, int)), onehot(np.zeros(N, int))),
           "educated guess (natural side)": (onehot(natural), onehot(natural))}


def fold_scores(pk, pg):
    return [evaluate(pk, pg, va)["score"] for _, va in FOLDS]


def report():
    base = fold_scores(*RESULTS["educated guess (natural side)"])
    rows = []
    for name, (pk, pg) in RESULTS.items():
        e = evaluate(pk, pg)
        d = np.array(fold_scores(pk, pg)) - base
        rows.append(dict(model=name, **{k: round(v, 4) for k, v in e.items()},
                         folds_beating_guess=f"{(d > 0).sum()}/{len(d)}", worst_fold_margin=round(d.min(), 4)))
    return pd.DataFrame(rows).set_index("model")


report()
""")

md(r"""
## 2. Plan A — pose geometry

The axis from kicker to keeper gives the kick's forward direction in the image; turned by 90° it is the **kicker's left** (x right, y down: `left = (fwd_y, -fwd_x)`). In the side-on broadcast view this axis points towards or away from the camera, so the keeper's change of size is used as well. Features (heights are the player's own median box height):

* keeper shift along the left axis from grid frame 9 to the last frames, its last-step velocity, change of size (signed towards the kicker's left), hip-over-ankle and shoulder-over-hip lean;
* kicker run-up along both axes, last-step velocity, shoulder / hip / knee / ankle vectors projected on both axes at the last frames, left–right keypoint confidence differences (which side faces the camera), ankle placement relative to the hips;
* preferred foot, gender, frame rate, clip length, image height, player sizes and role confidences.
""")

code(r"""
def seq(i, role):
    D, tr = TR["dets"][i], TR["tracks"][i][role]
    B, K = np.full((T, 4), np.nan), np.full((T, 17, 3), np.nan)
    for t, j in enumerate(tr):
        if j is not None:
            B[t], K[t] = D[t]["boxes"][j], D[t]["kp"][j]
    return B, K


def kp_mean(K, t, ids, thr=0.3):
    pts = K[t, ids]
    ok = pts[:, 2] > thr
    return pts[ok, :2].mean(0) if ok.any() else np.full(2, np.nan)


def feats_a(i):
    m = TR["meta"][i]
    Bk, Kk = seq(i, "kicker")
    Bg, Kg = seq(i, "keeper")
    ck = np.stack([(Bk[:, 0] + Bk[:, 2]) / 2, (Bk[:, 1] + Bk[:, 3]) / 2], 1)
    cg = np.stack([(Bg[:, 0] + Bg[:, 2]) / 2, (Bg[:, 1] + Bg[:, 3]) / 2], 1)
    hk, hg = np.nanmedian(Bk[:, 3] - Bk[:, 1]) if np.isfinite(Bk).any() else np.nan, \
        np.nanmedian(Bg[:, 3] - Bg[:, 1]) if np.isfinite(Bg).any() else np.nan
    a = TR["tracks"][i]["anchor"]
    both = np.isfinite(ck[:, 0]) & np.isfinite(cg[:, 0])
    v = np.nanmedian(cg[both] - ck[both], 0) if both.any() else np.full(2, np.nan)
    fwd = v / (np.linalg.norm(v) + 1e-9)
    left = np.array([fwd[1], -fwd[0]])
    side = -np.sign(fwd[0])                          # +1: goal on the image left, kicker's left = towards the camera
    f = dict(foot=foot[i], female=float(C["gender"].iloc[i] == "F"), fps=C["fps"].iloc[i], duration=C["duration"].iloc[i],
             height=m["H"], k_h=hk / m["H"], g_h=hg / m["H"], pk=TR["tracks"][i]["pk"], pg=TR["tracks"][i]["pg"],
             goal_left=float(fwd[0] < 0) if np.isfinite(fwd[0]) else np.nan, axis_dy=fwd[1],
             dist=np.linalg.norm(v) / hg if np.isfinite(hg) else np.nan)

    def proj(c, t0, t1, ax, h):
        return float((c[t1] - c[t0]) @ ax / h) if np.isfinite(c[t0, 0]) and np.isfinite(c[t1, 0]) else np.nan

    for back in (0, 1, 3):
        f[f"g_lat_{back}"] = proj(cg, a, T - 1 - back, left, hg)
        f[f"g_fwd_{back}"] = proj(cg, a, T - 1 - back, fwd, hg)
    f["g_lat_v"] = proj(cg, T - 4, T - 1, left, hg)
    hgt = Bg[:, 3] - Bg[:, 1]
    f["g_depth"] = side * np.log(hgt[T - 1] / hgt[a]) if np.isfinite(hgt[[a, T - 1]]).all() else np.nan
    f["g_depth_v"] = side * np.log(hgt[T - 1] / hgt[T - 4]) if np.isfinite(hgt[[T - 4, T - 1]]).all() else np.nan
    when = (("anchor", a), ("last3", T - 3), ("last", T - 1))
    for tag, t in when:
        hip, ank, sho = kp_mean(Kg, t, [11, 12]), kp_mean(Kg, t, [15, 16]), kp_mean(Kg, t, [5, 6])
        f[f"g_lean_{tag}"] = (hip - ank) @ left / hg
        f[f"g_shlean_{tag}"] = (sho - hip) @ left / hg
    first = int(np.argmax(np.isfinite(ck[:, 0]))) if np.isfinite(ck[:, 0]).any() else 0
    f["k_run_left"], f["k_run_fwd"] = proj(ck, first, a, left, hk), proj(ck, first, a, fwd, hk)
    f["k_v_left"], f["k_v_fwd"] = proj(ck, T - 4, T - 1, left, hk), proj(ck, T - 4, T - 1, fwd, hk)
    for tag, t in when:
        for nm, (l, r) in dict(sh=(5, 6), hip=(11, 12), knee=(13, 14), ank=(15, 16)).items():
            ok = Kk[t, l, 2] > 0.3 and Kk[t, r, 2] > 0.3
            vec = (Kk[t, l, :2] - Kk[t, r, :2]) / hk if ok else np.full(2, np.nan)
            f[f"k_{nm}_L_{tag}"], f[f"k_{nm}_F_{tag}"] = vec @ left, vec @ fwd
            f[f"k_{nm}_dc_{tag}"] = Kk[t, l, 2] - Kk[t, r, 2]
        hipc = kp_mean(Kk, t, [11, 12])
        for nm, j in (("lank", 15), ("rank", 16)):
            ok = Kk[t, j, 2] > 0.3
            f[f"k_{nm}_L_{tag}"] = (Kk[t, j, :2] - hipc) @ left / hk if ok else np.nan
            f[f"k_{nm}_F_{tag}"] = (Kk[t, j, :2] - hipc) @ fwd / hk if ok else np.nan
    for k in [k for k in f if k.startswith(("g_lat", "g_depth", "g_lean", "g_shlean", "k_run_left", "k_v_left"))]:
        f[k + "_xfoot"] = f[k] * foot[i]             # the same feature in the kicker's natural-side frame
    return f


FA = pd.DataFrame([feats_a(i) for i in range(N)]).replace([np.inf, -np.inf], np.nan)
XA = FA.values.astype(np.float32)
print("plan A features:", XA.shape, "| missing share:", round(float(np.isnan(XA).mean()), 3))


def gbm():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=25,
                                          l2_regularization=1.0, random_state=0)


def oof_and_test(fit_predict):
    # fit_predict(train_idx, predict_idx) -> (pk, pg) for predict_idx. Returns out-of-fold public + full-fit private.
    pk, pg = np.zeros((N, 3)), np.zeros((N, 3))
    for tr, va in FOLDS:
        pk[va], pg[va] = fit_predict(tr, va)
    pk[Q], pg[Q] = fit_predict(P, Q)
    return pk, pg


def full3(model, X, y):                              # class probabilities for all 3 classes even if one is absent
    p = np.zeros((len(X), 3))
    p[:, model.classes_.astype(int)] = model.predict_proba(X)
    return p


def plan_a(tr, te):
    mk, mg = gbm().fit(XA[tr], yk[tr]), gbm().fit(XA[tr], yg[tr])
    return full3(mk, XA[te], yk), full3(mg, XA[te], yg)


t0 = time.time()
RESULTS["A: pose geometry + GBM"] = oof_and_test(plan_a)
print(f"plan A in {time.time() - t0:.0f} s")
report()
""")

md(r"""
## 3. Plan B — V-JEPA 2 features

**B1** is a multinomial logistic regression on the three views' SSv2 attentive-pool vectors and SSv2 logits plus the preferred foot. **B2** is a two-layer transformer probe over the 96 pooled encoder tokens (3 views × 8 time steps × 2 × 2 positions) with a foot token and a learned query. Both are trained on every clip **and its mirror image** (mirrored views, `left`↔`right` for both labels, foot swapped); at prediction time the mirrored prediction is swapped back and averaged with the original.
""")

code(r"""
def b1_x(idx, mirror):
    v = slice(3, 6) if mirror else slice(0, 3)
    f = -foot[idx] if mirror else foot[idx]
    return np.concatenate([POOL[idx, v].reshape(len(idx), -1), LOGIT[idx, v].reshape(len(idx), -1), f[:, None]], 1)


def plan_b1(tr, te, C_reg=0.02):
    X = np.concatenate([b1_x(tr, False), b1_x(tr, True)])
    sc = StandardScaler().fit(X)
    out = []
    for y in (yk, yg):
        lab = np.concatenate([y[tr], FLIP[y[tr].astype(int)]])
        m = LogisticRegression(C=C_reg, max_iter=3000).fit(sc.transform(X), lab)
        p = full3(m, sc.transform(b1_x(te, False)), y) + full3(m, sc.transform(b1_x(te, True)), y)[:, FLIP]
        out.append(p / 2)
    return out


t0 = time.time()
RESULTS["B1: V-JEPA 2 pooled + LR"] = oof_and_test(plan_b1)
print(f"plan B1 in {time.time() - t0:.0f} s")

# Which view carries the signal? The same model on one view at a time (out-of-fold only, not used for the submission).
ALL_POOL, ALL_LOGIT = POOL.copy(), LOGIT.copy()
for v, name in enumerate(["scene", "kicker", "keeper"]):
    keep = [v, v + 3]
    POOL, LOGIT = np.zeros_like(ALL_POOL), np.zeros_like(ALL_LOGIT)
    POOL[:, keep], LOGIT[:, keep] = ALL_POOL[:, keep], ALL_LOGIT[:, keep]
    pk, pg = np.zeros((N, 3)), np.zeros((N, 3))
    for tr, va in FOLDS:
        pk[va], pg[va] = plan_b1(tr, va)
    e = evaluate(pk, pg)
    print(f"B1 on the {name} view only: kick {e['kick']:.3f}, keeper {e['keeper']:.3f}, score {e['score']:.4f}")
POOL, LOGIT = ALL_POOL, ALL_LOGIT


# B1b: the same linear model on the raw encoder tokens: per view, the mean token and the motion over the window
# (mean of the last two time steps minus the first two).
def b1b_x(idx, mirror):
    v = slice(3, 6) if mirror else slice(0, 3)
    tok = TOK[idx, v].astype(np.float32).reshape(len(idx), 3, 8, 4, -1)      # views x time x 2x2 positions x dims
    mean = tok.mean((2, 3)).reshape(len(idx), -1)
    motion = (tok[:, :, -2:].mean((2, 3)) - tok[:, :, :2].mean((2, 3))).reshape(len(idx), -1)
    f = -foot[idx] if mirror else foot[idx]
    return np.concatenate([mean, motion, f[:, None]], 1)


def plan_b1b(tr, te, C_reg=0.01):
    X = np.concatenate([b1b_x(tr, False), b1b_x(tr, True)])
    sc = StandardScaler().fit(X)
    out = []
    for y in (yk, yg):
        lab = np.concatenate([y[tr], FLIP[y[tr].astype(int)]])
        m = LogisticRegression(C=C_reg, max_iter=3000).fit(sc.transform(X), lab)
        p = full3(m, sc.transform(b1b_x(te, False)), y) + full3(m, sc.transform(b1b_x(te, True)), y)[:, FLIP]
        out.append(p / 2)
    return out


t0 = time.time()
RESULTS["B1b: V-JEPA 2 token means + motion + LR"] = oof_and_test(plan_b1b)
print(f"plan B1b in {time.time() - t0:.0f} s")
report()
""")

code(r"""
class Probe(nn.Module):
    def __init__(self, d_in=1024, d=256, n_tok=96, heads=4, layers=2, drop=0.2):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d))
        self.pos = nn.Parameter(torch.randn(1, n_tok, d) * 0.02)
        self.foot = nn.Linear(1, d)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)
        self.head_k, self.head_g = nn.Linear(d, 3), nn.Linear(d, 3)

    def forward(self, x, f):
        z = torch.cat([self.proj(x) + self.pos, self.foot(f)[:, None]], 1)
        z = self.enc(self.drop(z))
        p = self.norm(self.attn(self.q.expand(len(z), -1, -1), z, z)[0][:, 0])
        return self.head_k(p), self.head_g(p)


def b2_x(idx, mirror):
    v = slice(3, 6) if mirror else slice(0, 3)
    return TOK[idx, v].reshape(len(idx), 96, 1024), (-foot[idx] if mirror else foot[idx])[:, None]


def plan_b2(tr, te, seeds=(0, 1, 2), epochs=30, bs=64, lr=3e-4):
    Xo, fo = b2_x(tr, False)
    Xm, fm = b2_x(tr, True)
    X = torch.from_numpy(np.concatenate([Xo, Xm]))
    Fo = torch.from_numpy(np.concatenate([fo, fm]).astype(np.float32))
    Yk = torch.from_numpy(np.concatenate([yk[tr], FLIP[yk[tr].astype(int)]]).astype(np.int64))
    Yg = torch.from_numpy(np.concatenate([yg[tr], FLIP[yg[tr].astype(int)]]).astype(np.int64))
    out_k, out_g = np.zeros((len(te), 3)), np.zeros((len(te), 3))
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        m = Probe().to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.05)
        steps = epochs * int(np.ceil(len(X) / bs))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
        m.train()
        for ep in range(epochs):
            perm = torch.randperm(len(X))
            for s in range(0, len(X), bs):
                b = perm[s:s + bs]
                lk, lg = m(X[b].to(DEVICE).float(), Fo[b].to(DEVICE))
                loss = 0.7 * F.cross_entropy(lk, Yk[b].to(DEVICE), label_smoothing=0.1) \
                    + 0.3 * F.cross_entropy(lg, Yg[b].to(DEVICE), label_smoothing=0.1)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        m.eval()
        with torch.no_grad():
            for mirror in (False, True):
                x, f = b2_x(te, mirror)
                pk, pg = [], []
                for s in range(0, len(te), 256):
                    a, b = m(torch.from_numpy(x[s:s + 256]).to(DEVICE).float(),
                             torch.from_numpy(f[s:s + 256].astype(np.float32)).to(DEVICE))
                    pk.append(a.softmax(1).cpu().numpy())
                    pg.append(b.softmax(1).cpu().numpy())
                pk, pg = np.concatenate(pk), np.concatenate(pg)
                if mirror:
                    pk, pg = pk[:, FLIP], pg[:, FLIP]
                out_k += pk
                out_g += pg
    return out_k / out_k.sum(1, keepdims=True), out_g / out_g.sum(1, keepdims=True)


t0 = time.time()
RESULTS["B2: V-JEPA 2 tokens + attention probe"] = oof_and_test(plan_b2)
print(f"plan B2 in {time.time() - t0:.0f} s")
report()
""")

md(r"""
## 4. Plan C — stacking

A second-level logistic regression per target takes the log-probabilities of A, B1 and B2 (out-of-fold, so it never sees a model's own training clips) and the preferred foot. Its own score is measured with the same source-grouped folds. If, for a target, the stack does not beat the educated guess in validation, that target falls back to the guess.
""")

code(r"""
BASE = ["A: pose geometry + GBM", "B1: V-JEPA 2 pooled + LR", "B1b: V-JEPA 2 token means + motion + LR",
        "B2: V-JEPA 2 tokens + attention probe"]
for name, fn in (("D: VideoMAE fine-tuned on the end crops", "q4_ft_probs.npz"),
                 ("E: VideoMAE fine-tuned on the full clip", "q4_fullvid_probs.npz")):
    found = glob.glob(f"/kaggle/input/**/{fn}", recursive=True)
    if found:                                        # optional: out-of-fold probabilities of the fine-tuned video models
        z = np.load(found[0], allow_pickle=True)
        order = pd.Series(np.arange(len(z["clip"])), index=z["clip"]).reindex(C["clip"]).values
        RESULTS[name] = (z["kick"][order], z["keeper"][order])
        BASE.append(name)
        print("added", name, evaluate(*RESULTS[name]))


def stack_x(k):                                      # k = 0 kick, 1 keeper
    return np.concatenate([np.log(RESULTS[n][k] + 1e-4) for n in BASE] + [foot[:, None]], 1)


def plan_c(tr, te):
    out = []
    for k, y in ((0, yk), (1, yg)):
        X = stack_x(k)
        m = LogisticRegression(C=0.5, max_iter=2000).fit(X[tr], y[tr])
        out.append(full3(m, X[te], y))
    return out


STACK = "C: stack of " + " + ".join(n.split(":")[0] for n in BASE)
RESULTS[STACK] = oof_and_test(plan_c)
RESULTS["C': mean of base models"] = (np.mean([RESULTS[n][0] for n in BASE], 0), np.mean([RESULTS[n][1] for n in BASE], 0))
REPORT = report()
REPORT
""")

md(r"""
## 5. Submission
""")

code(r"""
guess = RESULTS["educated guess (natural side)"]
best = REPORT.drop(index=["majority (left, left)", "educated guess (natural side)"])["score"].idxmax()
pk, pg = RESULTS[best]
use_k = evaluate(pk, pg)["kick"] > evaluate(*guess)["kick"]
use_g = evaluate(pk, pg)["keeper"] > evaluate(*guess)["keeper"]
pred_k = (pk if use_k else guess[0])[Q].argmax(1)
pred_g = (pg if use_g else guess[1])[Q].argmax(1)
sub = pd.DataFrame({"clip": C["clip"].values[Q], "kick_direction": np.array(KICK)[pred_k],
                    "goalkeeper_direction": np.array(GK)[pred_g], "goal_outcome": "goal"})
template = pd.read_csv(find_one("submission_template.csv")) if glob.glob("/kaggle/input/**/submission_template.csv", recursive=True) else None
if template is not None:
    sub = template[["clip"]].merge(sub, on="clip", how="left")
    assert sub.notna().all().all() and len(sub) == len(template)
sub.to_csv(f"{OUT}/submission.csv", index=False)
for name in BASE + [STACK]:
    k, g = RESULTS[name]
    pd.DataFrame({"clip": C["clip"].values[Q], "kick_direction": np.array(KICK)[k[Q].argmax(1)],
                  "goalkeeper_direction": np.array(GK)[g[Q].argmax(1)], "goal_outcome": "goal"}) \
        .to_csv(f"{OUT}/submission_{name.split(':')[0].strip().replace(chr(39), 'p')}.csv", index=False)
np.savez_compressed(f"{OUT}/q4_probs.npz", clip=C["clip"].values,
                    **{name.split(":")[0].strip().replace("'", "p") + "_" + t: RESULTS[name][j]
                       for name in RESULTS for j, t in enumerate(("kick", "keeper"))})
REPORT.to_csv(f"{OUT}/q4_cv_report.csv")
print(f"submission from '{best}' (kick from {'model' if use_k else 'guess'}, keeper from {'model' if use_g else 'guess'}):",
      len(sub), "rows")
print(sub.kick_direction.value_counts().to_dict(), sub.goalkeeper_direction.value_counts().to_dict())
""")

notebook(cells, "q4_train.ipynb", gpu=True)


# =============================================================================================== q4_finetune
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Q4 · Step 3 — fine-tuning a pretrained video model end to end

Inputs: the output of **q4_extract** (the 256×256 crops). The frozen V-JEPA 2 features of step 2 never change; here a smaller pretrained video transformer, **VideoMAE-base fine-tuned on Something-Something v2** (`MCG-NJU/videomae-base-finetuned-ssv2`, a dataset built around the direction of motion), is trained end to end on the **kicker** and **scene** views of the last 0.6 s.

* Both views go through the same backbone; their mean-pooled tokens and the preferred foot feed two heads (kick, keeper).
* Augmentation: mirror image with swapped labels and foot (p = 0.5), a random crop of 85–100 % of the view, mild brightness/contrast jitter.
* Same 5 source-grouped folds as step 2, so the out-of-fold probabilities can be stacked there; private-clip probabilities are the average of the 5 fold models, each with mirror test-time augmentation.

Output: `q4_ft_probs.npz` (attach it to step 2, which adds it to the stack as model **D**). GPU T4 ×2, about 45 min. In the editor (interactive session) it runs one short fold as a smoke test.
""")

code(r"""
import os, glob, pickle, time, warnings
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from transformers import VideoMAEModel
warnings.filterwarnings("ignore")
RUN_TYPE = os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "")
SMOKE = os.environ.get("Q4_SMOKE", "1" if RUN_TYPE == "Interactive" else "0") == "1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("q4_out")
os.makedirs(OUT, exist_ok=True)


def find_one(name, roots=("/kaggle/input", "/kaggle/working", "/content", ".")):
    for root in roots:
        hits = sorted(glob.glob(os.path.join(root, "**", name), recursive=True), key=len)
        if hits:
            return hits[0]
    raise FileNotFoundError(name)


C = pd.read_csv(find_one("q4_clips.csv"))
with open(find_one("q4_crops.pkl"), "rb") as fh:
    CROPS = pickle.load(fh)
N = len(C)
KICK, GK = ["left", "middle", "right"], ["left", "stands in the middle", "right"]
FLIP = np.array([2, 1, 0])
pub = C["split"].eq("public").values
P, Q = np.where(pub)[0], np.where(~pub)[0]
yk = C["kick_direction"].map({k: i for i, k in enumerate(KICK)}).fillna(-1).astype(int).values
yg = C["goalkeeper_direction"].map({k: i for i, k in enumerate(GK)}).fillna(-1).astype(int).values
foot = np.where(C["preferred_foot"].eq("right"), 1.0, -1.0).astype(np.float32)
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)       # identical to step 2
FOLDS = [(P[a], P[b]) for a, b in sgkf.split(P, yk[P].astype(float), C["source_id"].values[P])]
print(f"{len(P)} public, {len(Q)} private | {torch.cuda.device_count()} GPU(s) | mode {'SMOKE' if SMOKE else 'FULL'}")
""")

md(r"""
## 1. Data
""")

code(r"""
VIEWS, SIZE = (1, 0), 224                            # kicker, scene
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class Clips(Dataset):
    def __init__(self, idx, train, mirror=False):
        self.idx, self.train, self.mirror = np.asarray(idx), train, mirror

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        rng = np.random.default_rng() if self.train else None
        flip = (rng.random() < 0.5) if self.train else self.mirror
        clips = []
        for v in VIEWS:
            frames = np.stack([cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[..., ::-1] for b in CROPS[i][v]])
            T_, H, W = frames.shape[:3]
            if self.train:                           # the same random crop on every frame of the clip
                s = int(H * rng.uniform(0.85, 1.0))
                y0, x0 = rng.integers(0, H - s + 1), rng.integers(0, W - s + 1)
                frames = frames[:, y0:y0 + s, x0:x0 + s]
            frames = np.stack([cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_AREA) for f in frames])
            x = frames.astype(np.float32) / 255
            if self.train:
                x = np.clip((x - 0.5) * rng.uniform(0.85, 1.15) + 0.5 + rng.uniform(-0.08, 0.08), 0, 1)
            if flip:
                x = x[:, :, ::-1]
            clips.append(((x - MEAN) / STD).transpose(0, 3, 1, 2))
        lk, lg = yk[i], yg[i]
        if flip and lk >= 0:
            lk, lg = FLIP[lk], FLIP[lg]
        f = -foot[i] if flip else foot[i]
        return torch.from_numpy(np.ascontiguousarray(np.stack(clips))), torch.tensor([f]), lk, lg
""")

md(r"""
## 2. Model and training
""")

code(r"""
BACKBONE = "MCG-NJU/videomae-base-finetuned-ssv2"


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        try:
            self.bb = VideoMAEModel.from_pretrained(BACKBONE, attn_implementation="sdpa")
        except Exception:
            self.bb = VideoMAEModel.from_pretrained(BACKBONE)
        d = self.bb.config.hidden_size
        self.foot = nn.Linear(1, 32)
        self.head = nn.Sequential(nn.LayerNorm(len(VIEWS) * d + 32), nn.Dropout(0.3), nn.Linear(len(VIEWS) * d + 32, 6))

    def forward(self, x, f):                         # x: (B, V, T, 3, S, S)
        B, V = x.shape[:2]
        h = self.bb(pixel_values=x.flatten(0, 1)).last_hidden_state.mean(1).view(B, -1)
        out = self.head(torch.cat([h, self.foot(f)], 1))
        return out[:, :3], out[:, 3:]


EPOCHS, BS, LR = (1, 8, 3e-5) if SMOKE else (6, 8, 3e-5)


def predict(model, idx):
    model.eval()
    pk, pg = np.zeros((len(idx), 3)), np.zeros((len(idx), 3))
    with torch.no_grad():
        for mirror in (False, True):
            dl = DataLoader(Clips(idx, False, mirror), batch_size=16, num_workers=4)
            k_, g_ = [], []
            for x, f, _, _ in dl:
                with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                    a, b = model(x.to(DEVICE), f.to(DEVICE))
                k_.append(a.float().softmax(1).cpu().numpy())
                g_.append(b.float().softmax(1).cpu().numpy())
            k_, g_ = np.concatenate(k_), np.concatenate(g_)
            if mirror:
                k_, g_ = k_[:, FLIP], g_[:, FLIP]
            pk += k_ / 2
            pg += g_ / 2
    return pk, pg


def train_fold(tr, seed=0):
    torch.manual_seed(seed)
    net = Net().to(DEVICE)
    model = nn.DataParallel(net) if torch.cuda.device_count() > 1 else net
    params = [{"params": net.bb.parameters(), "lr": LR}, {"params": list(net.foot.parameters()) + list(net.head.parameters()), "lr": LR * 30}]
    opt = torch.optim.AdamW(params, weight_decay=0.05)
    dl = DataLoader(Clips(tr, True), batch_size=BS, shuffle=True, num_workers=4, drop_last=True)
    steps = EPOCHS * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[LR, LR * 30], total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        tot = 0.0
        for x, f, lk, lg in dl:
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                a, b = model(x.to(DEVICE), f.to(DEVICE))
                loss = 0.7 * F.cross_entropy(a.float(), lk.to(DEVICE), label_smoothing=0.1) \
                    + 0.3 * F.cross_entropy(b.float(), lg.to(DEVICE), label_smoothing=0.1)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        print(f"  epoch {ep + 1}/{EPOCHS}: loss {tot / len(dl):.4f}, {(time.time() - t0) / 60:.1f} min", flush=True)
    return model
""")

md(r"""
## 3. Five source-grouped folds
""")

code(r"""
PK, PG = np.zeros((N, 3)), np.zeros((N, 3))
folds = FOLDS[:1] if SMOKE else FOLDS
for f, (tr, va) in enumerate(folds):
    if SMOKE:
        tr, va = tr[:64], va[:32]
    print(f"fold {f + 1}/{len(folds)}: {len(tr)} train clips, {len(va)} validation clips", flush=True)
    model = train_fold(tr, seed=f)
    PK[va], PG[va] = predict(model, va)
    ak, ag = (PK[va].argmax(1) == yk[va]).mean(), (PG[va].argmax(1) == yg[va]).mean()
    print(f"fold {f + 1}: kick {ak:.3f}, keeper {ag:.3f}, score {0.7 * ak + 0.3 * ag:.4f}", flush=True)
    qk, qg = predict(model, Q if not SMOKE else Q[:16])
    PK[Q if not SMOKE else Q[:16]] += qk / len(folds)
    PG[Q if not SMOKE else Q[:16]] += qg / len(folds)
    del model
    torch.cuda.empty_cache()

done = np.concatenate([va if not SMOKE else va[:32] for _, va in folds])
ak, ag = (PK[done].argmax(1) == yk[done]).mean(), (PG[done].argmax(1) == yg[done]).mean()
print(f"out-of-fold: kick {ak:.4f}, keeper {ag:.4f}, score {0.7 * ak + 0.3 * ag:.4f} on {len(done)} clips")
np.savez_compressed(f"{OUT}/q4_ft_probs.npz", clip=C["clip"].values, kick=PK, keeper=PG)
sub = pd.DataFrame({"clip": C["clip"].values[Q], "kick_direction": np.array(KICK)[PK[Q].argmax(1)],
                    "goalkeeper_direction": np.array(GK)[PG[Q].argmax(1)], "goal_outcome": "goal"})
sub.to_csv(f"{OUT}/submission_D.csv", index=False)
""")

notebook(cells, "q4_finetune.ipynb", gpu=True)

# The same notebook on the kicker view alone, with another seed and 8 epochs: model D2 (a second, different
# fine-tuned model for the stack).
cells = copy.deepcopy(cells)
for c in cells:
    for old, new in (("VIEWS, SIZE = (1, 0), 224                            # kicker, scene",
                      "VIEWS, SIZE = (1,), 224                              # kicker only"),
                     ("(6, 8, 3e-5)", "(8, 8, 3e-5)"),
                     ("model = train_fold(tr, seed=f)", "model = train_fold(tr, seed=100 + f)"),
                     ("q4_ft_probs.npz", "q4_ft2_probs.npz"), ("submission_D.csv", "submission_D2.csv"),
                     ("on the **kicker** and **scene** views of the last 0.6 s.",
                      "on the **kicker** view of the last 0.6 s (8 epochs, another seed)."),
                     ("stack as model **D**", "stack as model **D2**")):
        c.source = c.source.replace(old, new)
notebook(cells, "q4_finetune_kicker.ipynb", gpu=True)

# D2 again with a third set of seeds: model D3 (the stack averages out the seed-to-seed noise of fine-tuning).
cells = copy.deepcopy(cells)
for c in cells:
    for old, new in (("model = train_fold(tr, seed=100 + f)", "model = train_fold(tr, seed=200 + f)"),
                     ("q4_ft2_probs.npz", "q4_ft3_probs.npz"), ("submission_D2.csv", "submission_D3.csv"),
                     ("(8 epochs, another seed).", "(8 epochs, a third seed)."),
                     ("stack as model **D2**", "stack as model **D3**")):
        c.source = c.source.replace(old, new)
notebook(cells, "q4_finetune_kicker3.ipynb", gpu=True)


# =============================================================================================== q4_fullvid
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Q4 · Step 4 — the whole clip: VideoMAE on 16 frames spread over the full video

Steps 1–3 look only at the last 0.6 s. The run-up (where the kicker starts, the angle and rhythm of the approach) happens earlier, so this model sees the **whole pre-contact clip**: 16 frames evenly spaced from the first to the last frame, the full broadcast frame resized to 224×224, through **VideoMAE-base fine-tuned on Something-Something v2**, trained end to end.

* Mirror augmentation with swapped labels and foot (p = 0.5), a random crop of 90–100 %, brightness/contrast jitter.
* Same 5 source-grouped folds as step 2; private-clip probabilities are the average of the 5 fold models with mirror test-time augmentation.

Inputs: the competition data and the output of **q4_extract** (only `q4_clips.csv`, for the clip order). Output: `q4_fullvid_probs.npz` (model **E** in step 2). GPU T4 ×2, about 45 min. In the editor (interactive session) it runs one short fold as a smoke test.
""")

code(r"""
import os, glob, time, warnings, multiprocessing
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from transformers import VideoMAEModel
warnings.filterwarnings("ignore")
RUN_TYPE = os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "")
SMOKE = os.environ.get("Q4_SMOKE", "1" if RUN_TYPE == "Interactive" else "0") == "1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("q4_out")
os.makedirs(OUT, exist_ok=True)


def find_one(name, roots=("/kaggle/input", "/kaggle/working", "/content", ".")):
    for root in roots:
        hits = sorted(glob.glob(os.path.join(root, "**", name), recursive=True), key=len)
        if hits:
            return hits[0]
    raise FileNotFoundError(name)


C = pd.read_csv(find_one("q4_clips.csv"))
N = len(C)
KICK, GK = ["left", "middle", "right"], ["left", "stands in the middle", "right"]
FLIP = np.array([2, 1, 0])
pub = C["split"].eq("public").values
P, Q = np.where(pub)[0], np.where(~pub)[0]
yk = C["kick_direction"].map({k: i for i, k in enumerate(KICK)}).fillna(-1).astype(int).values
yg = C["goalkeeper_direction"].map({k: i for i, k in enumerate(GK)}).fillna(-1).astype(int).values
foot = np.where(C["preferred_foot"].eq("right"), 1.0, -1.0).astype(np.float32)
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)       # identical to step 2
FOLDS = [(P[a], P[b]) for a, b in sgkf.split(P, yk[P].astype(float), C["source_id"].values[P])]
PUB_DIR = os.path.dirname(find_one(C["clip"].iloc[P[0]]))
PRIV_DIR = os.path.dirname(find_one(C["clip"].iloc[Q[0]]))
PATHS = [f"{PUB_DIR if p else PRIV_DIR}/{c}" for p, c in zip(pub, C["clip"])]
print(f"{len(P)} public, {len(Q)} private | {torch.cuda.device_count()} GPU(s) | mode {'SMOKE' if SMOKE else 'FULL'}")
""")

md(r"""
## 1. Sixteen frames from the whole clip
""")

code(r"""
T, SIZE = 16, 224


def sample_clip(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_AREA))
    cap.release()
    if not frames:
        return np.zeros((T, SIZE, SIZE, 3), np.uint8)
    idx = np.linspace(0, len(frames) - 1, T).round().astype(int)
    return np.stack([frames[i][..., ::-1] for i in idx])


todo = list(range(N)) if not SMOKE else list(FOLDS[0][0][:64]) + list(FOLDS[0][1][:32]) + list(Q[:16])
FRAMES = np.zeros((N, T, SIZE, SIZE, 3), np.uint8)
t0 = time.time()
with multiprocessing.get_context("fork").Pool(4) as pool:
    for k, (i, arr) in enumerate(zip(todo, pool.imap(sample_clip, [PATHS[i] for i in todo], chunksize=4))):
        FRAMES[i] = arr
        if (k + 1) % 400 == 0:
            print(f"decoded {k + 1}/{len(todo)} clips, {(time.time() - t0) / 60:.1f} min", flush=True)
print(f"decoded {len(todo)} clips in {(time.time() - t0) / 60:.1f} min")
""")

md(r"""
## 2. Model and training
""")

code(r"""
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class Clips(Dataset):
    def __init__(self, idx, train, mirror=False):
        self.idx, self.train, self.mirror = np.asarray(idx), train, mirror

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        x = FRAMES[i]
        rng = np.random.default_rng() if self.train else None
        flip = (rng.random() < 0.5) if self.train else self.mirror
        if self.train:                               # the same random crop on every frame of the clip
            s = int(SIZE * rng.uniform(0.9, 1.0))
            y0, x0 = rng.integers(0, SIZE - s + 1, 2)
            x = np.stack([cv2.resize(f[y0:y0 + s, x0:x0 + s], (SIZE, SIZE)) for f in x])
        x = x.astype(np.float32) / 255
        if self.train:
            x = np.clip((x - 0.5) * rng.uniform(0.85, 1.15) + 0.5 + rng.uniform(-0.08, 0.08), 0, 1)
        if flip:
            x = x[:, :, ::-1]
        x = ((x - MEAN) / STD).transpose(0, 3, 1, 2)
        lk, lg = yk[i], yg[i]
        if flip and lk >= 0:
            lk, lg = FLIP[lk], FLIP[lg]
        f = -foot[i] if flip else foot[i]
        return torch.from_numpy(np.ascontiguousarray(x)), torch.tensor([f]), lk, lg


BACKBONE = "MCG-NJU/videomae-base-finetuned-ssv2"


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        try:
            self.bb = VideoMAEModel.from_pretrained(BACKBONE, attn_implementation="sdpa")
        except Exception:
            self.bb = VideoMAEModel.from_pretrained(BACKBONE)
        d = self.bb.config.hidden_size
        self.foot = nn.Linear(1, 32)
        self.head = nn.Sequential(nn.LayerNorm(d + 32), nn.Dropout(0.3), nn.Linear(d + 32, 6))

    def forward(self, x, f):                         # x: (B, T, 3, S, S)
        h = self.bb(pixel_values=x).last_hidden_state.mean(1)
        out = self.head(torch.cat([h, self.foot(f)], 1))
        return out[:, :3], out[:, 3:]


EPOCHS, BS, LR = (1, 8, 3e-5) if SMOKE else (8, 8, 3e-5)


def predict(model, idx):
    model.eval()
    pk, pg = np.zeros((len(idx), 3)), np.zeros((len(idx), 3))
    with torch.no_grad():
        for mirror in (False, True):
            dl = DataLoader(Clips(idx, False, mirror), batch_size=16, num_workers=4)
            k_, g_ = [], []
            for x, f, _, _ in dl:
                with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                    a, b = model(x.to(DEVICE), f.to(DEVICE))
                k_.append(a.float().softmax(1).cpu().numpy())
                g_.append(b.float().softmax(1).cpu().numpy())
            k_, g_ = np.concatenate(k_), np.concatenate(g_)
            if mirror:
                k_, g_ = k_[:, FLIP], g_[:, FLIP]
            pk += k_ / 2
            pg += g_ / 2
    return pk, pg


def train_fold(tr, seed=0):
    torch.manual_seed(seed)
    net = Net().to(DEVICE)
    model = nn.DataParallel(net) if torch.cuda.device_count() > 1 else net
    params = [{"params": net.bb.parameters(), "lr": LR},
              {"params": list(net.foot.parameters()) + list(net.head.parameters()), "lr": LR * 30}]
    opt = torch.optim.AdamW(params, weight_decay=0.05)
    dl = DataLoader(Clips(tr, True), batch_size=BS, shuffle=True, num_workers=4, drop_last=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[LR, LR * 30], total_steps=EPOCHS * len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        tot = 0.0
        for x, f, lk, lg in dl:
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                a, b = model(x.to(DEVICE), f.to(DEVICE))
                loss = 0.7 * F.cross_entropy(a.float(), lk.to(DEVICE), label_smoothing=0.1) \
                    + 0.3 * F.cross_entropy(b.float(), lg.to(DEVICE), label_smoothing=0.1)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        print(f"  epoch {ep + 1}/{EPOCHS}: loss {tot / len(dl):.4f}, {(time.time() - t0) / 60:.1f} min", flush=True)
    return model
""")

md(r"""
## 3. Five source-grouped folds
""")

code(r"""
PK, PG = np.zeros((N, 3)), np.zeros((N, 3))
folds = FOLDS[:1] if SMOKE else FOLDS
test_idx = Q[:16] if SMOKE else Q
done = []
for f, (tr, va) in enumerate(folds):
    if SMOKE:
        tr, va = tr[:64], va[:32]
    print(f"fold {f + 1}/{len(folds)}: {len(tr)} train clips, {len(va)} validation clips", flush=True)
    model = train_fold(tr, seed=f)
    PK[va], PG[va] = predict(model, va)
    done += list(va)
    ak, ag = (PK[va].argmax(1) == yk[va]).mean(), (PG[va].argmax(1) == yg[va]).mean()
    print(f"fold {f + 1}: kick {ak:.3f}, keeper {ag:.3f}, score {0.7 * ak + 0.3 * ag:.4f}", flush=True)
    qk, qg = predict(model, test_idx)
    PK[test_idx] += qk / len(folds)
    PG[test_idx] += qg / len(folds)
    del model
    torch.cuda.empty_cache()

done = np.array(done)
ak, ag = (PK[done].argmax(1) == yk[done]).mean(), (PG[done].argmax(1) == yg[done]).mean()
print(f"out-of-fold: kick {ak:.4f}, keeper {ag:.4f}, score {0.7 * ak + 0.3 * ag:.4f} on {len(done)} clips")
np.savez_compressed(f"{OUT}/q4_fullvid_probs.npz", clip=C["clip"].values, kick=PK, keeper=PG)
pd.DataFrame({"clip": C["clip"].values[Q], "kick_direction": np.array(KICK)[PK[Q].argmax(1)],
              "goalkeeper_direction": np.array(GK)[PG[Q].argmax(1)], "goal_outcome": "goal"}) \
    .to_csv(f"{OUT}/submission_E.csv", index=False)
""")

notebook(cells, "q4_fullvid.ipynb", gpu=True)


# =============================================================================================== q4_stack
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Q4 · Step 5 — stacking every model and writing the submission

Inputs: the outputs of **q4_train** (`q4_probs.npz`: out-of-fold public / full-fit private probabilities of A, B1, B1b, B2), the fine-tuned VideoMAE runs (`q4_ft_probs.npz` model D, `q4_ft2_probs.npz` D2, `q4_ft3_probs.npz` D3, `q4_ft4_probs.npz` D4), **q4_fullvid** (`q4_fullvid_probs.npz`, model E), **q4_pose** (`q4_pose_probs.npz`, model F), **q4_pose2** (`q4_pose2_probs.npz` F2, `q4_pose2m_probs.npz` F2m) and **q4_extract** (`q4_clips.csv`). Every model file except `q4_probs.npz` is optional. Nothing is retrained except the second-level models, so this runs in a few minutes on a CPU.

Every candidate is scored with the same 5 source-grouped folds. With a dozen base models, trying every combination (thousands of stacks) would pick the luckiest one, so the stacked models are chosen by **greedy forward selection**: start empty, add the model that most improves the out-of-fold score, stop when no model helps. The submission uses the candidate with the best out-of-fold score; for each target it falls back to the educated guess if the model does not beat it.
""")

code(r"""
import os, glob, itertools, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("q4_out")
os.makedirs(OUT, exist_ok=True)


def find_one(name, roots=("/kaggle/input", "/kaggle/working", "/content", ".")):
    for root in roots:
        hits = sorted(glob.glob(os.path.join(root, "**", name), recursive=True), key=len)
        if hits:
            return hits[0]
    return None


C = pd.read_csv(find_one("q4_clips.csv"))
N = len(C)
KICK, GK = ["left", "middle", "right"], ["left", "stands in the middle", "right"]
pub = C["split"].eq("public").values
P, Q = np.where(pub)[0], np.where(~pub)[0]
yk = C["kick_direction"].map({k: i for i, k in enumerate(KICK)}).values
yg = C["goalkeeper_direction"].map({k: i for i, k in enumerate(GK)}).values
foot = np.where(C["preferred_foot"].eq("right"), 1.0, -1.0)
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)       # identical to steps 2-4
FOLDS = [(P[a], P[b]) for a, b in sgkf.split(P, yk[P], C["source_id"].values[P])]
GOAL_ACC = (C["goal_outcome"].values[P] == "goal").mean()


def aligned(path):
    z = np.load(path, allow_pickle=True)
    order = pd.Series(np.arange(len(z["clip"])), index=z["clip"]).reindex(C["clip"]).values
    return {k: z[k][order] for k in z.files if k != "clip"}


M = {}
z = aligned(find_one("q4_probs.npz"))
for key, name in (("A", "A pose GBM"), ("B1", "B1 V-JEPA pooled LR"), ("B1b", "B1b V-JEPA tokens LR"), ("B2", "B2 V-JEPA probe")):
    M[name] = (z[f"{key}_kick"], z[f"{key}_keeper"])
for fn, name in (("q4_ft_probs.npz", "D VideoMAE end crops"), ("q4_ft2_probs.npz", "D2 VideoMAE kicker crop"),
                 ("q4_ft3_probs.npz", "D3 VideoMAE kicker crop, third seed"),
                 ("q4_ft4_probs.npz", "D4 VideoMAE kicker + keeper, one orientation, last 0.3 s"),
                 ("q4_ft5_probs.npz", "D5 VideoMAE kicker + keeper, one orientation, another seed"),
                 ("q4_ft6_probs.npz", "D6 VideoMAE kicker + keeper, mirror augmentation"),
                 ("q4_fullvid_probs.npz", "E VideoMAE full clip"), ("q4_pose_probs.npz", "F skeleton GRU"),
                 ("q4_pose2_probs.npz", "F2 skeleton GRU, camera removed, one orientation"),
                 ("q4_pose2m_probs.npz", "F2m skeleton GRU, camera removed, mirror augmentation"),
                 ("q4_pose3_probs.npz", "F3 skeleton GRU + kicker's feet (RTMW), camera removed"),
                 ("q4_g_probs.npz", "G CatBoost, last 5 frames (kicker) / last 3 (keeper), one kicking foot"),
                 ("q4_gm_probs.npz", "Gm CatBoost, last 5 frames, mirror augmentation"),
                 ("q4_g2_probs.npz", "G2 CatBoost, last 8 frames, RTMW 384 x 288, one kicking foot"),
                 ("q4_g2m_probs.npz", "G2m CatBoost, last 8 frames, mirror augmentation"),
                 ("q4_h_probs.npz", "H DINOv3 fine-tuned on the last frame"),
                 ("q4_h2_probs.npz", "H2 DINOv3 last frame, gentler fine-tuning, two seeds"),
                 ("q4_j_probs.npz", "J frozen pose features (ViTPose) + GRU, last 5 frames"),
                 ("q4_j3d_probs.npz", "J3d frozen SAM 3D Body + GRU, last 5 frames"),
                 ("q4_j3dp_probs.npz", "J3dp frozen SAM 3D Body, explicit 3D body only + GRU, last 5 frames"),
                 ("q4_g3_probs.npz", "G3 CatBoost, last 8 frames + SAM 3D Body geometry, one kicking foot"),
                 ("q4_g3m_probs.npz", "G3m CatBoost, last 8 frames + SAM 3D Body geometry, mirror augmentation"),
                 ("q4_j3d6_probs.npz", "J3d6 frozen SAM 3D Body + GRU, six seeds"),
                 ("q4_j3dp6_probs.npz", "J3dp6 frozen SAM 3D Body, explicit 3D body only + GRU, six seeds"),
                 ("q4_j3km_probs.npz", "J3km SAM 3D Body keypoints only + GRU, mirror augmentation"),
                 ("q4_j3dh_probs.npz", "J3dh frozen SAM 3D Body (ViT-H) + GRU, last 5 frames"),
                 ("q4_j3dph_probs.npz", "J3dph frozen SAM 3D Body (ViT-H), explicit 3D body only + GRU"),
                 ("q4_j3dt_probs.npz", "J3dt frozen SAM 3D Body + GRU, 40 ms grid over the last 0.2 s"),
                 ("q4_j3dtp_probs.npz", "J3dtp frozen SAM 3D Body, explicit 3D body only + GRU, 40 ms grid"),
                 ("q4_k3d_probs.npz", "K3d goalkeeper's SAM 3D Body + GRU, 40 ms grid over the last 0.12 s"),
                 ("q4_k3dp_probs.npz", "K3dp goalkeeper's SAM 3D Body, explicit 3D body only + GRU"),
                 ("q4_g4_probs.npz", "G4 CatBoost, 3D geometry on the 40 ms grid for both players, one kicking foot"),
                 ("q4_g4m_probs.npz", "G4m CatBoost, 3D geometry on the 40 ms grid for both players, mirror augmentation"),
                 ("q4_j3dl2_probs.npz", "L2 linear model on SAM 3D Body features (last frame + mean), C=0.003"),
                 ("q4_j3dl1_probs.npz", "L1 linear model on SAM 3D Body features (last frame + mean), C=0.01"),
                 ("q4_n5_probs.npz", "N5 CatBoost, 2D features + NLF 3D geometry on the 40 ms grid, both players"),
                 ("q4_g5_probs.npz", "G5 CatBoost, G4's features + NLF 3D geometry, both players"),
                 ("q4_l3_probs.npz", "L3 linear model on SAM 3D Body features, five native frames, C=0.001"),
                 ("q4_lg_probs.npz", "LG linear model on SAM 3D Body features, kicker's 40 ms grid, C=0.003"),
                 ("q4_lg1_probs.npz", "LG1 linear model on SAM 3D Body features, kicker's 40 ms grid, C=0.001"),
                 ("q4_lk_probs.npz", "LK linear model on SAM 3D Body features, goalkeeper's 40 ms grid, C=0.003"),
                 ("q4_lk1_probs.npz", "LK1 linear model on SAM 3D Body features, goalkeeper's 40 ms grid, C=0.001"),
                 ("q4_l4_probs.npz", "L4 linear model on SAM 3D Body features, five native frames, C=0.0003"),
                 ("q4_lg2_probs.npz", "LG2 linear model on SAM 3D Body features, kicker's 40 ms grid, C=0.0003"),
                 ("q4_lk2_probs.npz", "LK2 linear model on SAM 3D Body features, goalkeeper's 40 ms grid, C=0.0003"),
                 ("q4_j3ds1_probs.npz", "J3ds1 frozen SAM 3D Body + GRU of width 64, six seeds"),
                 ("q4_j3ds3_probs.npz", "J3ds3 frozen SAM 3D Body + GRU with dropout 0.5 and input noise 0.1, six seeds"),
                 ("q4_ln_probs.npz", "LN linear model on NLF joints, kicker's 40 ms grid, C=0.003"),
                 ("q4_ln1_probs.npz", "LN1 linear model on NLF joints, kicker's 40 ms grid, C=0.001"),
                 ("q4_lnk_probs.npz", "LNK linear model on NLF joints, goalkeeper's 40 ms grid, C=0.003"),
                 ("q4_lsn_probs.npz", "LSN linear model on SAM 3D Body + NLF features, kicker's 40 ms grid, C=0.001"),
                 ("q4_l0_probs.npz", "L0 linear model on SAM 3D Body features, last frame only, C=0.001"),
                 ("q4_l0m_probs.npz", "L0m linear model on the last frame with mirror augmentation + TTA, C=0.001"),
                 ("q4_l0m3_probs.npz", "L0m3 linear model on the last frame with mirror augmentation + TTA, C=0.003"),
                 ("q4_lda_probs.npz", "LDA shrinkage LDA on SAM 3D Body features (last frame + mean)"),
                 ("q4_len_probs.npz", "LEN elastic-net logistic regression on SAM 3D Body features (last frame + mean)"),
                 ("q4_g6_probs.npz", "G6 CatBoost, G4 with the goal direction measured in 3D, one kicking foot"),
                 ("q4_g6m_probs.npz", "G6m CatBoost, G4 with the goal direction measured in 3D, mirror augmentation"),
                 ("q4_g7_probs.npz", "G7 CatBoost, G6 with every feature relative to its source video, one kicking foot"),
                 ("q4_g7m_probs.npz", "G7m CatBoost, G6 with every feature relative to its source video, mirror augmentation"),
                 ("q4_g7c_probs.npz", "G7c CatBoost, source-relative features only, one kicking foot"),
                 ("q4_l3r_probs.npz", "L3r linear, native five frames, keypoints rotated into the 3D goal frame"),
                 ("q4_l3c_probs.npz", "L3c linear, native five frames, features centred on the source video"),
                 ("q4_l3b_probs.npz", "L3b linear, native five frames, raw + source-centred features"),
                 ("q4_l3rc_probs.npz", "L3rc linear, native five frames, rotated + source-centred"),
                 ("q4_lg1r_probs.npz", "LG1r linear, kicker's 40 ms grid, keypoints rotated into the 3D goal frame"),
                 ("q4_lg1c_probs.npz", "LG1c linear, kicker's 40 ms grid, features centred on the source video"),
                 ("q4_lg1b_probs.npz", "LG1b linear, kicker's 40 ms grid, raw + source-centred features"),
                 ("q4_lg1rc_probs.npz", "LG1rc linear, kicker's 40 ms grid, rotated + source-centred"),
                 ("q4_lk1r_probs.npz", "LK1r linear, goalkeeper's grid, keypoints rotated into the 3D goal frame"),
                 ("q4_lk1c_probs.npz", "LK1c linear, goalkeeper's grid, features centred on the source video"),
                 ("q4_lk1b_probs.npz", "LK1b linear, goalkeeper's grid, raw + source-centred features"),
                 ("q4_lk1rc_probs.npz", "LK1rc linear, goalkeeper's grid, rotated + source-centred"),
                 ("q4_g8_probs.npz", "G8 CatBoost, G7 with the goal side canonical (goal-left clips mirrored)"),
                 ("q4_g8n_probs.npz", "G8n CatBoost, G6 with the goal side canonical (goal-left clips mirrored), no centring"),
                 ("q4_g10_probs.npz", "G10 CatBoost, G8n on test-time-augmented SAM 3D Body estimates"),
                 ("q4_g10c_probs.npz", "G10c CatBoost, G8 (goal side canonical + source-centred) on test-time-augmented estimates"),
                 ("q4_g11_probs.npz", "G11 CatBoost, G7 (one kicking foot + source-centred) on test-time-augmented estimates"),
                 ("q4_g12a_probs.npz", "G12a CatBoost, G6 with one seed (control for the self-training run)"),
                 ("q4_g12b_probs.npz", "G12b CatBoost, G6 with one seed + self-training on the private clips"),
                 ("q4_gl_probs.npz", "GL logistic regression on G6's features"),
                 ("q4_gx_probs.npz", "GX extra-trees on G6's features"),
                 ("q4_gb_probs.npz", "GB LightGBM on G6's features"),
                 ("q4_g14_probs.npz", "G14 CatBoost, G6 on the longer 3D grid (the kicker back to -0.44 s)"),
                 ("q4_lg12_probs.npz", "LG12 linear, kicker's 12-point grid, last frame + mean"),
                 ("q4_lg12e_probs.npz", "LG12e linear, kicker's 12-point grid, last frame + late and early means"),
                 ("q4_lk8_probs.npz", "LK8 linear, goalkeeper's 8-point grid, last frame + mean"),
                 ("q4_lk8e_probs.npz", "LK8e linear, goalkeeper's 8-point grid, last frame + late and early means"),
                 ("q4_lg6_probs.npz", "LG6 linear, kicker's last 6 grid points (control for LG12)"),
                 ("q4_gb2_probs.npz", "GB2 LightGBM on G6's features, five seeds"),
                 ("q4_gb3_probs.npz", "GB3 LightGBM, slower learning (1500 rounds at 0.012)"),
                 ("q4_gb4_probs.npz", "GB4 LightGBM, 7 leaves"),
                 ("q4_gb5_probs.npz", "GB5 LightGBM, 31 leaves"),
                 ("q4_gb6_probs.npz", "GB6 LightGBM, 12% of the features per tree"),
                 ("q4_gb7_probs.npz", "GB7 LightGBM, extra-trees splits"),
                 ("q4_gbm_probs.npz", "GBm LightGBM, mirror augmentation"),
                 ("q4_gb2d_probs.npz", "GB2d LightGBM, 2D features only"),
                 ("q4_gb3d_probs.npz", "GB3d LightGBM, 3D geometry only"),
                 ("q4_gbl_probs.npz", "GBL LightGBM on G14's long-window features, five seeds"),
                 ("q4_gblm_probs.npz", "GBLm LightGBM on G14's long-window features, mirror augmentation"),
                 ("q4_gbl3_probs.npz", "GBL3 LightGBM on G14's long-window features, slower learning"),
                 ("q4_gbj_probs.npz", "GBj LightGBM on G6's features, the kick and keeper models see both players"),
                 ("q4_tp_probs.npz", "TP TabPFN v2 on G6's features"),
                 ("q4_tpm_probs.npz", "TPm TabPFN v2 on G6's features, mirror augmentation"),
                 ("q4_gblx_probs.npz", "GBLx LightGBM on G14's long-window features, each branch with the other player's features")):
    path = find_one(fn)
    if path:
        z = aligned(path)
        M[name] = (z["kick"], z["keeper"])
natural = np.where(foot > 0, 0, 2)
onehot = lambda lbl: np.eye(3)[lbl]
GUESS = (onehot(natural), onehot(natural))
print("base models:", list(M))
""")

code(r"""
def evaluate(pk, pg, idx=P):
    ak, ag = (pk[idx].argmax(1) == yk[idx]).mean(), (pg[idx].argmax(1) == yg[idx]).mean()
    return dict(kick=ak, keeper=ag, score=0.7 * ak + 0.3 * ag, old_score=0.6 * ak + 0.25 * ag + 0.15 * GOAL_ACC)


def fold_margin(pk, pg):
    d = [evaluate(pk, pg, va)["score"] - evaluate(*GUESS, va)["score"] for _, va in FOLDS]
    return sum(x > 0 for x in d), min(d)


def full3(model, X):
    p = np.zeros((len(X), 3))
    p[:, model.classes_.astype(int)] = model.predict_proba(X)
    return p


def stack(names, C_reg=0.5, cross=False):
    # cross=True: the kick stacker also sees each model's keeper probabilities, and the keeper stacker the kick ones
    out = []
    for k, y in ((0, yk), (1, yg)):
        parts = [np.log(M[n][k] + 1e-4) for n in names] + ([np.log(M[n][1 - k] + 1e-4) for n in names] if cross else [])
        X = np.concatenate(parts + [foot[:, None]], 1)
        p = np.zeros((N, 3))
        for tr, va in FOLDS:
            p[va] = full3(LogisticRegression(C=C_reg, max_iter=3000).fit(X[tr], y[tr].astype(int)), X[va])
        p[Q] = full3(LogisticRegression(C=C_reg, max_iter=3000).fit(X[P], y[P].astype(int)), X[Q])
        out.append(p)
    return tuple(out)


def greedy(names, tol=1e-4):
    # forward selection: add the model that most improves the out-of-fold score, stop when nothing helps
    chosen, best, path = [], -np.inf, []
    while len(chosen) < len(names):
        s, n = max((evaluate(*stack(chosen + [n]))["score"], n) for n in names if n not in chosen)
        if s <= best + tol:
            break
        chosen, best = chosen + [n], s
        path.append(f"+{n.split()[0]} {s:.4f}")
    return chosen, path


def stack1(names, k, C_reg=0.5):                     # one target only (k = 0 kick, 1 keeper)
    y = (yk, yg)[k]
    X = np.concatenate([np.log(M[n][k] + 1e-4) for n in names] + [foot[:, None]], 1)
    p = np.zeros((N, 3))
    for tr, va in FOLDS:
        p[va] = full3(LogisticRegression(C=C_reg, max_iter=3000).fit(X[tr], y[tr].astype(int)), X[va])
    p[Q] = full3(LogisticRegression(C=C_reg, max_iter=3000).fit(X[P], y[P].astype(int)), X[Q])
    return p


def greedy1(names, k, tol=1e-4):
    # forward selection for one target: the kick and the keeper stackers may use different models
    y, chosen, best, path = (yk, yg)[k], [], -np.inf, []
    while len(chosen) < len(names):
        s, n = max(((stack1(chosen + [n], k)[P].argmax(1) == y[P]).mean(), n) for n in names if n not in chosen)
        if s <= best + tol:
            break
        chosen, best = chosen + [n], s
        path.append(f"+{n.split()[0]} {s:.4f}")
    return chosen, path


def nested_greedy1(names, k, tol=1e-4):
    # honest estimate of "greedy selection + stacker" for one target: the selection is redone inside each outer fold,
    # on the other four folds only, so the outer fold's labels never influence which models are chosen
    y, pred = (yk, yg)[k], np.zeros((N, 3))
    for o, (_, va_o) in enumerate(FOLDS):
        inner = [FOLDS[j][1] for j in range(len(FOLDS)) if j != o]
        idx_in = np.concatenate(inner)

        def design(sel):
            return np.concatenate([np.log(M[n][k] + 1e-4) for n in sel] + [foot[:, None]], 1)

        def inner_acc(sel):
            X, p = design(sel), np.zeros((N, 3))
            for j, va_j in enumerate(inner):
                tr_j = np.concatenate([inner[m] for m in range(len(inner)) if m != j])
                p[va_j] = full3(LogisticRegression(C=0.5, max_iter=3000).fit(X[tr_j], y[tr_j].astype(int)), X[va_j])
            return (p[idx_in].argmax(1) == y[idx_in]).mean()

        chosen, best = [], -np.inf
        while len(chosen) < len(names):
            s, n = max((inner_acc(chosen + [n]), n) for n in names if n not in chosen)
            if s <= best + tol:
                break
            chosen, best = chosen + [n], s
        X = design(chosen)
        pred[va_o] = full3(LogisticRegression(C=0.5, max_iter=3000).fit(X[idx_in], y[idx_in].astype(int)), X[va_o])
    return pred


CANDS = {"educated guess": GUESS}
CANDS.update({f"{n} (alone)": M[n] for n in M})
names = list(M)
key = {n.split()[0]: n for n in names}
chosen, path = greedy(names)
print("greedy forward selection:", " | ".join(path))
CANDS["stack: " + " + ".join(n.split()[0] for n in chosen)] = stack(chosen)
CANDS["stack, kick and keeper cross-fed: " + " + ".join(n.split()[0] for n in chosen)] = stack(chosen, cross=True)
CANDS["stack: all models"] = stack(names)
for c_reg in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2):   # no selection, only the regularisation strength varies
    CANDS[f"stack: all models, C={c_reg}"] = stack(names, C_reg=c_reg)


# Two label-free feature families on top of the log-probabilities, still without any model selection:
# * amb: each model's left/right ambiguity |log P(left) - log P(right)| and max(P(left), P(right)) — a linear stacker
#   cannot express "the sides are tied, so it is probably the middle" from the log-probabilities alone;
# * src: each model's left/right log-odds minus its mean over the clip's source (public and private clips together,
#   no labels involved). Sources are balanced in the kick direction, so a whole compilation leaning one way is the
#   camera or the compilation's look, not the kickers; shrunk towards zero for small sources.
SRC = C["source_id"].values
# camera geometry (step 12): |azimuth| of the goal direction from the image axis; 0 = side-on. Clips seen from behind
# the goal or behind the kicker (|azimuth| > 25 deg, ~13%) score far lower, and the models' cues mean different
# things there, so one more family lets the stacker weigh the 3D-geometry models differently on those clips.
AZ, AZ_HI = None, np.zeros(N)
_axis = find_one("q4_axis.npz")
if _axis:
    _za = aligned(_axis)
    _dax = _za["cam_t"][:, 1] - _za["cam_t"][:, 0]
    _az = np.degrees(np.arctan2(_dax[:, 2], _dax[:, 0]))
    AZ = np.where(_az > 90, _az - 180, np.where(_az < -90, _az + 180, _az))
    AZ_HI = (np.abs(np.nan_to_num(AZ, nan=0.0)) > 25).astype(float)
    print(f"camera azimuth known for {np.isfinite(AZ).mean():.1%} of the clips; |azimuth| > 25 deg: {int(AZ_HI[P].sum())} public, "
          f"{int(AZ_HI[Q].sum())} private")


def src_center(v, shrink=5.0):
    out = v.copy()
    for s in np.unique(SRC):
        m = SRC == s
        out[m] = v[m] - v[m].mean(0, keepdims=True) * (m.sum() / (m.sum() + shrink))
    return out


def design_x(names, k, amb=False, src=False):
    parts = [np.log(M[n][k] + 1e-4) for n in names]
    d = np.stack([np.log(M[n][k][:, 0] + 1e-4) - np.log(M[n][k][:, 2] + 1e-4) for n in names], 1)
    if amb:
        parts += [np.abs(d), np.stack([np.maximum(M[n][k][:, 0], M[n][k][:, 2]) for n in names], 1)]
    if src:
        parts += [src_center(d)]
    return np.concatenate(parts + [foot[:, None]], 1)


def stack_x(names, C_reg, amb=False, src=False):
    out = []
    for k, y in ((0, yk), (1, yg)):
        X = design_x(names, k, amb, src)
        p = np.zeros((N, 3))
        for tr, va in FOLDS:
            p[va] = full3(LogisticRegression(C=C_reg, max_iter=3000).fit(X[tr], y[tr].astype(int)), X[va])
        p[Q] = full3(LogisticRegression(C=C_reg, max_iter=3000).fit(X[P], y[P].astype(int)), X[Q])
        out.append(p)
    return tuple(out)


for c_reg in (0.005, 0.01, 0.02):
    CANDS[f"stack+amb: all models, C={c_reg}"] = stack_x(names, c_reg, amb=True)
    CANDS[f"stack+src: all models, C={c_reg}"] = stack_x(names, c_reg, src=True)
    CANDS[f"stack+amb+src: all models, C={c_reg}"] = stack_x(names, c_reg, amb=True, src=True)

GEO = [n for n in names if n.split()[0] in ("G4", "G4m", "G5", "N5", "G6", "G6m", "G7", "G7m", "G7c", "G8", "G8n", "G10", "G10c", "G11", "G12a", "G12b", "GL", "GX", "GB", "G14", "GB2", "GB3", "GB4", "GB5", "GB6", "GB7", "GBm", "GB2d", "GB3d", "GBL", "GBLm", "GBL3", "GBLx", "GBj", "TP", "TPm", "K3d", "K3dp", "J3dt", "J3dtp", "L3", "LG1", "LG12", "LG12e")]


def stack_az(names, C_reg):
    # the plain design plus the high-azimuth flag and, for the 3D-geometry models, their log-probabilities on those
    # clips only (an interaction): the stacker can trust the rotated-frame models more where the camera is not side-on
    out = []
    for k, y in ((0, yk), (1, yg)):
        X = np.concatenate([design_x(names, k), AZ_HI[:, None]] + [np.log(M[n][k] + 1e-4) * AZ_HI[:, None] for n in GEO], 1)
        p = np.zeros((N, 3))
        for tr, va in FOLDS:
            p[va] = full3(LogisticRegression(C=C_reg, max_iter=3000).fit(X[tr], y[tr].astype(int)), X[va])
        p[Q] = full3(LogisticRegression(C=C_reg, max_iter=3000).fit(X[P], y[P].astype(int)), X[Q])
        out.append(p)
    return tuple(out)


if AZ is not None:
    for c_reg in (0.005, 0.01, 0.02):
        CANDS[f"stack+az: all models, C={c_reg}"] = stack_az(names, c_reg)


# The middle classes are rare (kick 14%, goalkeeper 5%) and the stackers almost never predict them. One number per
# target, a log-odds bonus for the middle class, is tuned for accuracy; its honest value comes from nested_bias.
BGRID = np.linspace(0, 2.5, 51)


def tune_bias(p, y, idx):
    lp = np.log(p[idx] + 1e-9)
    acc = [((lp + np.array([0.0, b, 0.0])).argmax(1) == y[idx]).mean() for b in BGRID]
    return float(BGRID[int(np.argmax(acc))])         # the smallest bonus among the best


def with_bias(p, b):
    q = p * np.exp(np.array([0.0, b, 0.0]))
    return q / q.sum(1, keepdims=True)


def nested_bias(names, C_reg):
    # the bonus is tuned on inner out-of-fold predictions of the other four folds only, then applied to the held-out fold
    out = []
    for k, y in ((0, yk), (1, yg)):
        X = np.concatenate([np.log(M[n][k] + 1e-4) for n in names] + [foot[:, None]], 1)
        pred = np.zeros((N, 3))
        for o, (tr_o, va_o) in enumerate(FOLDS):
            inner = [FOLDS[j][1] for j in range(len(FOLDS)) if j != o]
            p_in = np.zeros((N, 3))
            for j, va_j in enumerate(inner):
                tr_j = np.concatenate([inner[m] for m in range(len(inner)) if m != j])
                p_in[va_j] = full3(LogisticRegression(C=C_reg, max_iter=3000).fit(X[tr_j], y[tr_j].astype(int)), X[va_j])
            b = tune_bias(p_in, y, np.concatenate(inner))
            p_o = full3(LogisticRegression(C=C_reg, max_iter=3000).fit(X[tr_o], y[tr_o].astype(int)), X[va_o])
            pred[va_o] = with_bias(p_o, b)
        out.append(pred)
    return tuple(out)


BIAS = {}
for c_reg in (0.005, 0.01, 0.02, 0.05):
    pk0, pg0 = CANDS[f"stack: all models, C={c_reg}"]
    bk, bg = tune_bias(pk0, yk, P), tune_bias(pg0, yg, P)
    CANDS[f"stack+bias: all models, C={c_reg}"] = (with_bias(pk0, bk), with_bias(pg0, bg))
    BIAS[f"stack+bias: all models, C={c_reg}"] = (bk, bg)
print("middle-class bonus (kick, keeper):", {k.split("C=")[1]: v for k, v in BIAS.items()})


# A nonlinear middle detector on top of the stack: gradient boosting, middle vs rest, on every model's log-probabilities
# plus the ambiguity features, class-balanced. The left/right choice stays the plain stack's; a clip is called "middle"
# only when the detector's probability passes a threshold. Threshold and detector are tuned inside each fold (nested),
# the honest number; the submission version is fitted on all public clips with the threshold tuned on their
# out-of-fold detector scores.
try:
    from catboost import CatBoostClassifier
    from sklearn.metrics import roc_auc_score
    MID_CB = dict(iterations=400, learning_rate=0.03, depth=3, l2_leaf_reg=10, rsm=0.3, auto_class_weights="Balanced",
                  verbose=0, thread_count=4)
    TAUS = np.linspace(0.3, 0.95, 27)

    def mid_fit_predict(k, tr, te, seeds=(0, 1, 2)):
        X, y = design_x(names, k, amb=True), ((yk, yg)[k] == 1).astype(int)
        return np.mean([CatBoostClassifier(random_seed=s, **MID_CB).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] for s in seeds], 0)

    def mid_apply(p, pm, tau):
        q = p.copy()
        q[:, 1] = 0.0                                     # left/right from the stack only ...
        q[pm > tau] = np.array([0.0, 1.0, 0.0])           # ... unless the detector is confident
        return q

    def mid_tau(p, pm, y, idx):
        acc = [((mid_apply(p, pm, t)[idx].argmax(1)) == y[idx]).mean() for t in TAUS]
        return float(TAUS[int(np.argmax(acc))])           # the smallest threshold among the best (more middles)

    MID_OOF, MID_NESTED, MID_SUB = {}, {}, {}
    for k, y in ((0, yk), (1, yg)):
        p0 = CANDS["stack: all models, C=0.005"][k]
        pm = np.zeros(N)                                  # out-of-fold detector scores (outer folds)
        nested = np.zeros((N, 3))
        for o, (tr_o, va_o) in enumerate(FOLDS):
            pm[va_o] = mid_fit_predict(k, tr_o, va_o)
            inner = [FOLDS[j][1] for j in range(len(FOLDS)) if j != o]
            pm_in = np.zeros(N)
            for j, va_j in enumerate(inner):
                pm_in[va_j] = mid_fit_predict(k, np.concatenate([inner[m] for m in range(len(inner)) if m != j]), va_j, seeds=(0,))
            tau = mid_tau(p0, pm_in, y, np.concatenate(inner))
            nested[va_o] = mid_apply(p0, pm, tau)[va_o]
        pm[Q] = mid_fit_predict(k, P, Q)
        tau_all = mid_tau(p0, pm, y, P)
        MID_OOF[k], MID_NESTED[k], MID_SUB[k] = pm, nested, mid_apply(p0, pm, tau_all)
        tgt = ("kick", "keeper")[k]
        print(f"middle detector ({tgt}): AUC {roc_auc_score(y[P] == 1, pm[P]):.3f} | threshold on all public clips {tau_all:.2f} "
              f"-> predicted middle {int((MID_SUB[k][P].argmax(1) == 1).sum())} of {int((y[P] == 1).sum())} true, "
              f"accuracy {(MID_SUB[k][P].argmax(1) == y[P]).mean():.4f} (plain {(p0[P].argmax(1) == y[P]).mean():.4f}) | "
              f"nested accuracy {(nested[P].argmax(1) == y[P]).mean():.4f}")
    CANDS["stack+mid: all models, C=0.005"] = (MID_SUB[0], MID_SUB[1])
    MID_NESTED_SCORE = evaluate(MID_NESTED[0], MID_NESTED[1])
    print(f"stack+mid nested (detector and threshold tuned inside each fold): kick {MID_NESTED_SCORE['kick']:.4f}, "
          f"keeper {MID_NESTED_SCORE['keeper']:.4f}, score {MID_NESTED_SCORE['score']:.4f}")
except Exception as e:
    print("middle detector skipped:", repr(e)[:300])
ck, path_k = greedy1(names, 0)
cg, path_g = greedy1(names, 1)
print("per-target greedy, kick:", " | ".join(path_k), "|| keeper:", " | ".join(path_g))
nk, ng = nested_greedy1(names, 0), nested_greedy1(names, 1)
NESTED = evaluate(nk, ng)
print(f"nested CV of the per-target greedy procedure (selection redone inside each fold): kick {NESTED['kick']:.4f}, "
      f"keeper {NESTED['keeper']:.4f}, score {NESTED['score']:.4f}")
CANDS["per-target stack: kick " + " + ".join(n.split()[0] for n in ck) + "; keeper " + " + ".join(n.split()[0] for n in cg)] = \
    (stack1(ck, 0), stack1(cg, 1))
LAST5 = [n for n in names if n.split()[0] in ("G", "Gm", "G2", "G2m", "G3", "G3m", "G4", "G4m", "G5", "N5", "H", "H2", "J", "J3d", "J3dp",
                                               "J3d6", "J3dp6", "J3km", "J3dh", "J3dph", "J3dt", "J3dtp", "K3d", "K3dp", "L1", "L2", "L3",
                                               "L4", "LG", "LG1", "LG2", "LK", "LK1", "LK2", "J3ds1", "J3ds3", "LN", "LN1", "LNK", "LSN", "L0", "L0m", "L0m3", "LDA", "LEN", "Ball", "G6", "G6m", "G7", "G7m", "G7c", "G8", "G8n", "G10", "G10c", "G11", "G12a", "G12b", "GL", "GX", "GB",
                                               "L3r", "L3c", "L3b", "L3rc", "LG1r", "LG1c", "LG1b", "LG1rc", "LK1r", "LK1c", "LK1b", "LK1rc", "G14", "LG12", "LG12e", "LK8", "LK8e", "LG6", "GB2", "GB3", "GB4", "GB5", "GB6", "GB7", "GBm", "GB2d", "GB3d", "GBL", "GBLm", "GBL3", "GBLx", "GBj", "TP", "TPm")]
qpath = find_one("q4_g_probs.npz") or find_one("q4_gm_probs.npz")
if qpath and any(n in chosen for n in LAST5):
    # fallback: where the last-five-frame pose is unreliable, the best stack without the last-five-frame models
    QUAL = aligned(qpath)["quality"] > 0.5
    chosen_b, path_b = greedy([n for n in names if n not in LAST5])
    print(f"reliable last-five-frame pose: {QUAL[P].mean():.1%} of public clips | fallback stack:", " | ".join(path_b))
    full_, base_ = stack(chosen), stack(chosen_b)
    CANDS["stack with fallback where the pose is unreliable: " + " + ".join(n.split()[0] for n in chosen)] = \
        tuple(np.where(QUAL[:, None], a, b) for a, b in zip(full_, base_))
for combo in (("B1b", "B2", "D2", "D3", "F"), ("B1b", "D", "D2", "E", "F")):     # the stacks uploaded so far
    if all(c in key for c in combo):
        CANDS["stack: " + " + ".join(combo)] = stack([key[c] for c in combo])
CANDS["mean of all"] = (np.mean([M[n][0] for n in names], 0), np.mean([M[n][1] for n in names], 0))
rows = []
for name, (pk, pg) in CANDS.items():
    e = evaluate(pk, pg)
    wins, worst = fold_margin(pk, pg)
    rows.append(dict(model=name, **{k: round(v, 4) for k, v in e.items()}, folds_beating_guess=f"{wins}/5",
                     worst_fold_margin=round(worst, 4)))
REPORT = pd.DataFrame(rows).set_index("model").sort_values("score", ascending=False)
REPORT.to_csv(f"{OUT}/q4_stack_report.csv")
print(REPORT.head(25).to_string())
""")

code(r"""
def write(name, fn):
    pk, pg = CANDS[name]
    use_k = evaluate(pk, pg)["kick"] > evaluate(*GUESS)["kick"]
    use_g = evaluate(pk, pg)["keeper"] > evaluate(*GUESS)["keeper"]
    sub = pd.DataFrame({"clip": C["clip"].values[Q],
                        "kick_direction": np.array(KICK)[(pk if use_k else GUESS[0])[Q].argmax(1)],
                        "goalkeeper_direction": np.array(GK)[(pg if use_g else GUESS[1])[Q].argmax(1)],
                        "goal_outcome": "goal"})
    template = find_one("submission_template.csv")
    if template:
        t = pd.read_csv(template)
        sub = t[["clip"]].merge(sub, on="clip", how="left")
        assert sub.notna().all().all() and len(sub) == len(t)
    sub.to_csv(f"{OUT}/{fn}", index=False)
    print(f"{fn}: {name} (kick from {'model' if use_k else 'guess'}, keeper from {'model' if use_g else 'guess'})",
          sub.kick_direction.value_counts().to_dict(), sub.goalkeeper_direction.value_counts().to_dict())


# submission.csv: the best stack that involves no model selection (every model, only the regularisation tuned).
# Greedy selection looks better in-sample, but its nested estimate (selection redone inside each fold) is lower.
honest = [n for n in REPORT.index if n.startswith("stack: all models")]
best = max(honest, key=lambda n: REPORT.loc[n, "score"])
plain = REPORT.loc[best, "score"]
# the label-free feature families (amb / src) replace the plain stack only when they beat it clearly
extra = [n for n in REPORT.index if n.startswith(("stack+amb:", "stack+src:", "stack+amb+src:", "stack+az:"))]
if extra:
    best_x = max(extra, key=lambda n: REPORT.loc[n, "score"])
    print(f"best label-free feature family: {best_x} CV {REPORT.loc[best_x, 'score']:.4f} vs plain {plain:.4f}")
    if REPORT.loc[best_x, "score"] > plain + 0.002:
        best, plain = best_x, REPORT.loc[best_x, "score"]
if "MID_NESTED_SCORE" in globals() and MID_NESTED_SCORE["score"] > plain + 0.002:
    best, plain = "stack+mid: all models, C=0.005", MID_NESTED_SCORE["score"]
    print(f"middle detector taken for the submission on its nested score {plain:.4f}")
pk0, pg0 = CANDS[best]
print(f"{best}: kick confusion (rows = truth, columns = predicted)")
print(pd.crosstab(pd.Series(np.array(KICK)[yk[P].astype(int)], name="true"), pd.Series(np.array(KICK)[pk0[P].argmax(1)], name="predicted")))
print(pd.crosstab(pd.Series(np.array(GK)[yg[P].astype(int)], name="true"), pd.Series(np.array(GK)[pg0[P].argmax(1)], name="predicted")))
NESTED_BIAS = evaluate(*nested_bias(names, float(best.split("C=")[1]) if "C=" in best else 0.5))
final = best
if "C=" in best and NESTED_BIAS["score"] > plain + 0.002:
    final = "stack+bias: " + best[len("stack: "):]
print(f"{best}: CV {plain:.4f} | middle-class bonus tuned inside each fold (nested): kick {NESTED_BIAS['kick']:.4f}, "
      f"keeper {NESTED_BIAS['keeper']:.4f}, score {NESTED_BIAS['score']:.4f} | nested per-target greedy: {NESTED['score']:.4f}")
print(f"chosen for submission.csv: {final} (CV {REPORT.loc[final, 'score']:.4f})")
write(final, "submission.csv")
for i, name in enumerate(REPORT.drop(index="educated guess").index[:4]):
    write(name, f"submission_top{i + 1}.csv")
np.savez_compressed(f"{OUT}/q4_stack_oof.npz", clip=C["clip"].values, kick=pk0, keeper=pg0)
""")

md(r"""
## Where the errors are: per source, per camera geometry, per class
""")
code(r"""
# the chosen stack's out-of-fold predictions, by source: a source far below chance suggests a camera geometry the
# features do not handle (or a label convention of its own); a flipped left/right would then score high
src = C["source_id"].values
FLIP = np.array([2, 1, 0])                                                      # left <-> right
hit = pk0.argmax(1) == yk
lr = np.isin(yk, [0, 2])
yk_i = np.clip(np.nan_to_num(yk, nan=1.0), 0, 2).astype(int)                 # private labels are NaN
flip_hit = (pk0.argmax(1) == FLIP[yk_i]) & lr
rows = []
axis_path = find_one("q4_axis.npz")
AZ = None
if axis_path:
    za = aligned(axis_path)
    dax = za["cam_t"][:, 1] - za["cam_t"][:, 0]
    az = np.degrees(np.arctan2(dax[:, 2], dax[:, 0]))
    AZ = np.where(az > 90, az - 180, np.where(az < -90, az + 180, az))           # 0 = side-on, +-90 = along the axis
    SIDEX = np.sign(dax[:, 0])
for s in np.unique(src[P]):
    m = (src == s) & pub
    if m.sum() < 8:
        continue
    r = dict(source=s, n=int(m.sum()), kick_acc=round(hit[m].mean(), 3), flipped_acc=round(flip_hit[m & lr].mean(), 3) if (m & lr).any() else np.nan,
             keeper_acc=round((pg0.argmax(1) == yg)[m].mean(), 3), middle=round(np.mean(yk[m] == 1), 2),
             natural=round(np.mean(np.where(foot[m] > 0, yk[m] == 0, yk[m] == 2)), 2), fps=float(C["fps"].values[m][0]))
    if AZ is not None:
        r["abs_azimuth"], r["goal_right"] = round(float(np.nanmedian(np.abs(AZ[m]))), 0), round(float(np.nanmean(SIDEX[m] > 0)), 2)
    rows.append(r)
BY_SRC = pd.DataFrame(rows).sort_values("kick_acc")
print(f"sources with >= 8 public clips: {len(BY_SRC)}; clip-weighted kick accuracy {hit[P].mean():.4f}")
print("worst sources:")
print(BY_SRC.head(15).to_string(index=False))
print("best sources:")
print(BY_SRC.tail(8).to_string(index=False))
if AZ is not None:
    for lo, hi in ((0, 10), (10, 25), (25, 45), (45, 90)):
        m = pub & np.isfinite(AZ) & (np.abs(AZ) >= lo) & (np.abs(AZ) < hi)
        if m.sum():
            print(f"camera |azimuth| {lo:2d}-{hi:2d} deg: {m.sum():4d} clips, kick acc {hit[m].mean():.3f}, keeper acc {(pg0.argmax(1) == yg)[m].mean():.3f}")
if AZ is not None:
    hi = pub & (np.abs(np.nan_to_num(AZ, nan=0.0)) > 25)
    rows = [dict(model=n.split()[0], kick_hi=round((M[n][0].argmax(1) == yk)[hi].mean(), 3),
                 keeper_hi=round((M[n][1].argmax(1) == yg)[hi].mean(), 3), kick_all=round((M[n][0].argmax(1) == yk)[P].mean(), 3),
                 keeper_all=round((M[n][1].argmax(1) == yg)[P].mean(), 3)) for n in names]
    rows.append(dict(model="stack", kick_hi=round(hit[hi].mean(), 3), keeper_hi=round((pg0.argmax(1) == yg)[hi].mean(), 3),
                     kick_all=round(hit[P].mean(), 3), keeper_all=round((pg0.argmax(1) == yg)[P].mean(), 3)))
    print(f"per-model accuracy on the {int(hi.sum())} public clips with |azimuth| > 25 deg (best 14 by kick):")
    print(pd.DataFrame(rows).sort_values("kick_hi", ascending=False).head(14).to_string(index=False))
    for sgn, lab in ((1, "goal right of the kicker in the image"), (-1, "goal left")):
        m = pub & (SIDEX == sgn)
        print(f"{lab}: {int(m.sum())} clips, kick acc {hit[m].mean():.3f}, keeper acc {(pg0.argmax(1) == yg)[m].mean():.3f}")
    for name in ("stack+az: all models, C=0.005", "stack+amb+src: all models, C=0.005"):
        if name in CANDS:
            qk, qg = CANDS[name]
            print(f"{name}: |azimuth| > 25 kick {(qk.argmax(1) == yk)[hi].mean():.3f} keeper {(qg.argmax(1) == yg)[hi].mean():.3f} | "
                  f"side-on kick {(qk.argmax(1) == yk)[pub & ~hi].mean():.3f} keeper {(qg.argmax(1) == yg)[pub & ~hi].mean():.3f}")
# the middle class: can the stack rank it at all?
from sklearn.metrics import roc_auc_score
print(f"AUC of P(middle) for middle-vs-rest on public clips: {roc_auc_score(yk[P] == 1, pk0[P, 1]):.3f} "
      f"(middle recall at the top 10% of P(middle): {np.mean(yk[P][np.argsort(-pk0[P, 1])[:len(P) // 10]] == 1):.2f} precision)")
""")

notebook(cells, "q4_stack.ipynb", gpu=False)
stack_cells = copy.deepcopy(cells)


# =============================================================================================== q4_pose
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Q4 · Step 6 — skeletons: the two players as joints and bones over the last 2 s

The video models see pixels, including kit colours, adverts and lighting that say nothing about where the ball goes. Here each player is reduced to a **skeleton** — 17 joints connected by bones — so the model only sees how the bodies move.

1. **Boxes over 2 s.** The last 2 s of every clip on a 20 Hz grid (40 frames). The last 0.6 s reuse the kicker / goalkeeper tracks of step 1 (role accuracy 0.98 / 0.96); earlier frames are tracked backwards: in each frame YOLO26x looks only at a small window around where the player should be (4× his height, upscaled to 640 px), which finds small players far better than a full-frame pass.
2. **Joints.** **ViTPose-B** (`usyd-community/vitpose-base-simple`) is a top-down pose model: it is given each player's box, crops and upscales it, and returns 17 COCO joints with confidences. This is much sharper than keypoints from a detector looking at the whole frame.
3. **Skeleton sequence model.** Joints in units of the player's own height (relative to his box centre), plus each player's position relative to the kicker at the last frame → a bidirectional GRU with attention pooling → kick and keeper heads. Training uses mirror images (x flipped, left/right joints swapped, labels and foot swapped). Same 5 source-grouped folds as the other steps; private predictions average the fold models.

Inputs: the competition data and the output of **q4_extract** (`q4_clips.csv`, `q4_tracks.pkl`). Output: `q4_pose_kp.npz` (all skeletons) and `q4_pose_probs.npz` (model **F** for the stack). GPU T4 ×2, about 30 min. In the editor it runs on 48 clips as a smoke test.
""")

code(r"""
import os, sys, glob, time, pickle, subprocess, warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
warnings.filterwarnings("ignore")
RUN_TYPE = os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "")
SMOKE = os.environ.get("Q4_SMOKE", "1" if RUN_TYPE == "Interactive" else "0") == "1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NGPU = max(torch.cuda.device_count(), 1) if DEVICE == "cuda" else 1
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("q4_out")
os.makedirs(OUT, exist_ok=True)
try:
    import ultralytics
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "ultralytics==8.4.198"], check=True)
    import ultralytics
from ultralytics import YOLO
from transformers import AutoProcessor, VitPoseForPoseEstimation


def find_one(name, roots=("/kaggle/input", "/kaggle/working", "/content", ".")):
    for root in roots:
        hits = sorted(glob.glob(os.path.join(root, "**", name), recursive=True), key=len)
        if hits:
            return hits[0]
    raise FileNotFoundError(name)


C = pd.read_csv(find_one("q4_clips.csv"))
with open(find_one("q4_tracks.pkl"), "rb") as fh:
    TR = pickle.load(fh)
N = len(C)
KICK, GK = ["left", "middle", "right"], ["left", "stands in the middle", "right"]
FLIP = np.array([2, 1, 0])
pub = C["split"].eq("public").values
P, Q = np.where(pub)[0], np.where(~pub)[0]
yk = C["kick_direction"].map({k: i for i, k in enumerate(KICK)}).fillna(-1).astype(int).values
yg = C["goalkeeper_direction"].map({k: i for i, k in enumerate(GK)}).fillna(-1).astype(int).values
foot = np.where(C["preferred_foot"].eq("right"), 1.0, -1.0).astype(np.float32)
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)       # identical to the other steps
FOLDS = [(P[a], P[b]) for a, b in sgkf.split(P, yk[P].astype(float), C["source_id"].values[P])]
PUB_DIR = os.path.dirname(find_one(C["clip"].iloc[P[0]]))
PRIV_DIR = os.path.dirname(find_one(C["clip"].iloc[Q[0]]))
PATHS = [f"{PUB_DIR if p else PRIV_DIR}/{c}" for p, c in zip(pub, C["clip"])]
TODO = list(range(N)) if not SMOKE else list(P[:40]) + list(Q[:8])
print(f"{len(TODO)} clips | {NGPU} GPU(s) | mode {'SMOKE' if SMOKE else 'FULL'} | ultralytics {ultralytics.__version__}")
""")

md(r"""
## 1. Boxes over the last 2 s
""")

code(r"""
T2, DT2, M0 = 40, 0.05, 27                           # 40 frames at 20 Hz; frames 27-39 are the last 0.6 s of step 1
T1, DT1 = TR["T"], TR["DT"]


def read_window(path, fps_meta):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or fps_meta
    buf = deque(maxlen=int(np.ceil(2.1 * max(fps, fps_meta, 25))) + 4)
    ts, n = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        buf.append((n, f))
        n += 1
    cap.release()
    if n == 0:
        return None, None
    ts = np.asarray(ts)
    if n < 2 or not np.all(np.diff(ts) > 0):
        ts = np.arange(n) / fps_meta
    ts = ts - ts[0]
    grid = ts[-1] - DT2 * np.arange(T2)[::-1]
    idx = np.maximum(np.abs(ts[None, :] - grid[:, None]).argmin(1), buf[0][0])
    return [buf[j - buf[0][0]][1] for j in idx], grid >= -DT2 / 2


def old_boxes(i, role):                              # step-1 track on its 16-frame grid, gaps interpolated
    D, tr = TR["dets"][i], TR["tracks"][i][role]
    B = np.full((T1, 4), np.nan)
    for t, j in enumerate(tr):
        if j is not None:
            B[t] = D[t]["boxes"][j]
    ok = np.isfinite(B[:, 0])
    if not ok.any():
        return None
    for k in range(4):
        B[:, k] = np.interp(np.arange(T1), np.where(ok)[0], B[ok, k])
    return B


def crop_roi(frame, cx, cy, side, size=640):
    side = int(round(side))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    H, W = frame.shape[:2]
    canvas = np.zeros((side, side, 3), np.uint8)
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + side, W), min(y0 + side, H)
    if xb > xa and yb > ya:
        canvas[ya - y0:yb - y0, xa - x0:xb - x0] = frame[ya:yb, xa:xb]
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_LINEAR), (x0, y0, side / size)


def center(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def choose(boxes, prev, pred):
    if len(boxes) == 0:
        return None
    h = max(prev[3] - prev[1], 8.0)
    c = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1)
    dist = np.linalg.norm(c - pred, axis=1) / h
    j = int((dist + 0.5 * np.abs(np.log(np.maximum(boxes[:, 3] - boxes[:, 1], 1) / h))).argmin())
    return boxes[j] if dist[j] < 0.8 else None


def all_boxes(i, frames, det, kw):
    # (2, T2, 4) boxes for kicker / keeper and (2, T2) flags for frames where the box was not detected.
    B, miss = np.full((2, T2, 4), np.nan), np.ones((2, T2), bool)
    pos = np.clip((DT2 * (np.arange(M0, T2) - (T2 - 1)) + DT1 * (T1 - 1)) / DT1, 0, T1 - 1)
    prev, vel = [None, None], [np.zeros(2), np.zeros(2)]
    for p, role in enumerate(("kicker", "keeper")):
        ob = old_boxes(i, role)
        if ob is None:
            continue
        for k in range(4):
            B[p, M0:, k] = np.interp(pos, np.arange(T1), ob[:, k])
        miss[p, M0:] = False
        prev[p] = B[p, M0].copy()
    for m in range(M0 - 1, -1, -1):                  # backwards in time, one small window per player
        crops, info = [], []
        for p in range(2):
            if prev[p] is None:
                continue
            h = prev[p][3] - prev[p][1]
            pred = center(prev[p]) + vel[p]
            crop, tf = crop_roi(frames[m], pred[0], pred[1], max(4 * h, 160))
            crops.append(crop)
            info.append((p, tf, pred))
        if not crops:
            break
        for (p, (x0, y0, sc), pred), r in zip(info, det.predict(crops, **kw)):
            bx = (r.boxes.xyxy.cpu().numpy() * sc + np.array([x0, y0, x0, y0])) if r.boxes is not None and len(r.boxes) \
                else np.zeros((0, 4))
            b = choose(bx, prev[p], pred)
            if b is None:
                b = prev[p] + np.r_[vel[p], vel[p]]
            else:
                miss[p, m] = False
            vel[p] = 0.5 * vel[p] + 0.5 * (center(b) - center(prev[p]))
            prev[p] = b
            B[p, m] = b
    return B, miss
""")

md(r"""
## 2. Joints with ViTPose and the run on both GPUs
""")

code(r"""
for DET_W in ("yolo26x.pt", "yolo11x.pt"):           # download once, before the GPU threads start
    try:
        YOLO(DET_W)
        break
    except Exception as e:
        print(f"{DET_W} unavailable ({type(e).__name__})")
VP_ID = "usyd-community/vitpose-base-simple"
PROC = AutoProcessor.from_pretrained(VP_ID)


def load_models(g):
    dev = f"cuda:{g}" if DEVICE == "cuda" else "cpu"
    det = YOLO(DET_W)
    kw = dict(imgsz=640, conf=0.15, classes=[0], max_det=20, verbose=False, device=g if DEVICE == "cuda" else "cpu")
    if DEVICE == "cuda":
        try:
            det.predict(np.zeros((320, 320, 3), np.uint8), quantize=16, **kw)
            kw["quantize"] = 16
        except Exception:
            kw["half"] = True
    vp = VitPoseForPoseEstimation.from_pretrained(VP_ID).to(dev).eval()
    return det, kw, vp


@torch.no_grad()
def joints(vp, frames, B):
    # (2, T2, 17, 3) joints in frame pixels (x, y, confidence); zeros where a player has no box.
    out = np.zeros((2, T2, 17, 3), np.float32)
    imgs, boxes, where = [], [], []
    for m in range(T2):
        bb = [(p, B[p, m]) for p in range(2) if np.isfinite(B[p, m, 0])]
        if not bb:
            continue
        imgs.append(cv2.cvtColor(frames[m], cv2.COLOR_BGR2RGB))
        boxes.append([[b[0], b[1], b[2] - b[0], b[3] - b[1]] for _, b in bb])      # COCO x, y, w, h
        where.append([(p, m) for p, _ in bb])
    if not imgs:
        return out
    dev = next(vp.parameters()).device
    inputs = PROC(images=imgs, boxes=boxes, return_tensors="pt").to(dev)
    with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
        res = vp(pixel_values=inputs["pixel_values"])
    res.heatmaps = res.heatmaps.float()
    for img_res, wh in zip(PROC.post_process_pose_estimation(res, boxes=boxes), where):
        for r, (p, m) in zip(img_res, wh):
            out[p, m, :, :2] = r["keypoints"].cpu().numpy()
            out[p, m, :, 2] = r["scores"].cpu().numpy()
    return out


MODELS = [load_models(g) for g in range(NGPU)]       # loaded here, one after the other
KP = np.zeros((N, 2, T2, 17, 3), np.float32)
BX = np.full((N, 2, T2, 4), np.nan, np.float32)
MISS = np.ones((N, 2, T2), bool)
VALID = np.zeros((N, T2), bool)
FAILED = []


def prefetch(fn, items, depth=4, workers=2):
    with ThreadPoolExecutor(workers) as ex:
        it, q = iter(items), deque()
        for x in it:
            q.append(ex.submit(fn, x))
            if len(q) >= depth:
                break
        while q:
            yield q.popleft().result()
            nxt = next(it, None)
            if nxt is not None:
                q.append(ex.submit(fn, nxt))


def run(g, idx):
    det, kw, vp = MODELS[g]
    t0 = time.time()
    for k, (i, (frames, valid)) in enumerate(prefetch(lambda i: (i, read_window(PATHS[i], float(C["fps"].iloc[i]))), idx)):
        try:
            if frames is None:
                continue
            VALID[i] = valid
            BX[i], MISS[i] = all_boxes(i, frames, det, kw)
            KP[i] = joints(vp, frames, BX[i])
        except Exception as e:
            FAILED.append((C["clip"].iloc[i], repr(e)))
        if g == 0 and ((k + 1) % 100 == 0 or k + 1 == len(idx)):
            el = time.time() - t0
            print(f"skeletons: {(k + 1) * NGPU}/{len(TODO)} clips, {el / 60:.1f} min", flush=True)


with ThreadPoolExecutor(NGPU) as ex:
    for fut in [ex.submit(run, g, TODO[g::NGPU]) for g in range(NGPU)]:
        fut.result()
np.savez_compressed(f"{OUT}/q4_pose_kp.npz", clip=C["clip"].values, kp=KP, boxes=BX, miss=MISS, valid=VALID)
done = np.array(TODO)
print(f"failures: {len(FAILED)} {FAILED[:3]} | detected kicker boxes {1 - MISS[done, 0].mean():.1%}, "
      f"keeper {1 - MISS[done, 1].mean():.1%} | mean joint confidence kicker {KP[done, 0, :, :, 2].mean():.2f}, "
      f"keeper {KP[done, 1, :, :, 2].mean():.2f}")
""")

code(r"""
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
            (0, 5), (0, 6)]
show = [i for i in TODO if pub[i]][:4]
fig, axes = plt.subplots(len(show), 4, figsize=(12, 3.2 * len(show)), squeeze=False)
for row, i in zip(axes, show):
    frames, _ = read_window(PATHS[i], float(C["fps"].iloc[i]))
    for ax, m in zip(row, (0, 20, 33, 39)):
        img = frames[m].copy()
        for p, col in ((0, (255, 0, 255)), (1, (255, 170, 0))):          # BGR: kicker magenta, keeper blue
            kp = KP[i, p, m]
            for a, b in SKELETON:
                if kp[a, 2] > 0.3 and kp[b, 2] > 0.3:
                    cv2.line(img, tuple(kp[a, :2].astype(int)), tuple(kp[b, :2].astype(int)), col, 2, cv2.LINE_AA)
            for x, y, c in kp:
                if c > 0.3:
                    cv2.circle(img, (int(x), int(y)), 2, (255, 255, 255), -1, cv2.LINE_AA)
        b = BX[i, 0, m]
        if np.isfinite(b[0]):
            s = int(2.5 * (b[3] - b[1]))
            cx, cy = int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)
            img = img[max(cy - s, 0):cy + s, max(cx - s, 0):cx + s]
        ax.imshow(img[..., ::-1])
        ax.set_title(f"{C['clip'].iloc[i]} t={DT2 * (m - T2 + 1):+.2f} s", fontsize=8)
        ax.axis("off")
plt.tight_layout()
plt.savefig(f"{OUT}/q4_skeletons.png", dpi=80)
plt.show()
""")

md(r"""
## 3. Skeleton sequence model

Per frame and player: 17 joints as (x, y) relative to the player's box centre in units of his box height, plus confidence; the box centre relative to the kicker's position at the last frame and the box height (in keeper heights); a "detected" flag. Both players → 110 numbers per frame, 40 frames. A mirror image negates every x, swaps the left/right joints and swaps the labels and the foot.
""")

code(r"""
FLIP_KP = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15])


def features(i, mirror=False):
    kp, B = KP[i].copy(), BX[i].astype(np.float32)
    h = np.where(np.isfinite(B[..., 3]), B[..., 3] - B[..., 1], np.nan)
    cx, cy = (B[..., 0] + B[..., 2]) / 2, (B[..., 1] + B[..., 3]) / 2
    ref = np.array([cx[0, -1], cy[0, -1]]) if np.isfinite(cx[0, -1]) else np.array([np.nanmean(cx), np.nanmean(cy)])
    s = np.nanmedian(h[1]) if np.isfinite(h[1]).any() else (np.nanmedian(h) if np.isfinite(h).any() else 100.0)
    hh = np.where(np.isfinite(h) & (h > 1), h, s)[..., None]
    x = (kp[..., 0] - np.nan_to_num(cx)[..., None]) / hh
    y = (kp[..., 1] - np.nan_to_num(cy)[..., None]) / hh
    pos = np.stack([(cx - ref[0]) / s, (cy - ref[1]) / s, h / s], -1)
    if mirror:
        x, y, conf = -x[..., FLIP_KP], y[..., FLIP_KP], kp[..., 2][..., FLIP_KP]
        pos[..., 0] = -pos[..., 0]
    else:
        conf = kp[..., 2]
    f = np.concatenate([x, y, conf, np.nan_to_num(pos), (~MISS[i])[..., None].astype(np.float32)], -1)  # (2, T2, 55)
    f = np.nan_to_num(f) * (conf.max(-1, keepdims=True) > 0)
    return np.concatenate([f[0], f[1]], -1).astype(np.float32)                  # (T2, 110)


XS = np.stack([features(i) for i in range(N)])
XM = np.stack([features(i, True) for i in range(N)])
MASK = VALID.copy()
MASK[~MASK.any(1)] = True


class SeqNet(nn.Module):
    def __init__(self, d_in=110, d=128):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.GELU(), nn.Dropout(0.2))
        self.gru = nn.GRU(d, d, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.att = nn.Linear(2 * d, 1)
        self.foot = nn.Linear(1, 16)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * d + 16, 6))

    def forward(self, x, f, mask):
        h, _ = self.gru(self.inp(x))
        a = self.att(h).squeeze(-1).masked_fill(~mask, -1e4).softmax(1)
        o = self.head(torch.cat([(h * a[..., None]).sum(1), self.foot(f)], 1))
        return o[:, :3], o[:, 3:]


def fit_predict(tr, te, seeds=(0, 1, 2), epochs=60, bs=64, lr=2e-3):
    X = torch.from_numpy(np.concatenate([XS[tr], XM[tr]]))
    Fo = torch.from_numpy(np.concatenate([foot[tr], -foot[tr]])[:, None])
    Mk = torch.from_numpy(np.concatenate([MASK[tr], MASK[tr]]))
    Yk = torch.from_numpy(np.concatenate([yk[tr], FLIP[yk[tr]]]))
    Yg = torch.from_numpy(np.concatenate([yg[tr], FLIP[yg[tr]]]))
    pk, pg = np.zeros((len(te), 3)), np.zeros((len(te), 3))
    for seed in seeds:
        torch.manual_seed(seed)
        m = SeqNet().to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.05)
        steps = epochs * int(np.ceil(len(X) / bs))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
        m.train()
        for ep in range(epochs):
            perm = torch.randperm(len(X))
            for s in range(0, len(X), bs):
                b = perm[s:s + bs]
                x = X[b].to(DEVICE) + 0.02 * torch.randn_like(X[b].to(DEVICE))
                lk, lg = m(x, Fo[b].to(DEVICE), Mk[b].to(DEVICE))
                loss = 0.7 * F.cross_entropy(lk, Yk[b].to(DEVICE), label_smoothing=0.1) \
                    + 0.3 * F.cross_entropy(lg, Yg[b].to(DEVICE), label_smoothing=0.1)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        m.eval()
        with torch.no_grad():
            for Xt, f, flip in ((XS[te], foot[te], False), (XM[te], -foot[te], True)):
                a, b = m(torch.from_numpy(Xt).to(DEVICE), torch.from_numpy(f[:, None]).to(DEVICE),
                         torch.from_numpy(MASK[te]).to(DEVICE))
                a, b = a.softmax(1).cpu().numpy(), b.softmax(1).cpu().numpy()
                pk += a[:, FLIP] if flip else a
                pg += b[:, FLIP] if flip else b
    return pk / pk.sum(1, keepdims=True), pg / pg.sum(1, keepdims=True)


PK, PG = np.zeros((N, 3)), np.zeros((N, 3))
use = set(TODO)
for f, (tr, va) in enumerate(FOLDS):
    tr, va = np.array([i for i in tr if i in use]), np.array([i for i in va if i in use])
    if len(va) == 0 or len(tr) < 8:
        continue
    PK[va], PG[va] = fit_predict(tr, va)
    ak, ag = (PK[va].argmax(1) == yk[va]).mean(), (PG[va].argmax(1) == yg[va]).mean()
    print(f"fold {f + 1}: kick {ak:.3f}, keeper {ag:.3f}, score {0.7 * ak + 0.3 * ag:.4f}", flush=True)
trp, tq = np.array([i for i in P if i in use]), np.array([i for i in Q if i in use])
PK[tq], PG[tq] = fit_predict(trp, tq)
done = np.array([i for i in P if i in use])
ak, ag = (PK[done].argmax(1) == yk[done]).mean(), (PG[done].argmax(1) == yg[done]).mean()
print(f"out-of-fold: kick {ak:.4f}, keeper {ag:.4f}, score {0.7 * ak + 0.3 * ag:.4f} on {len(done)} clips")
np.savez_compressed(f"{OUT}/q4_pose_probs.npz", clip=C["clip"].values, kick=PK, keeper=PG)
pd.DataFrame({"clip": C["clip"].values[Q], "kick_direction": np.array(KICK)[PK[Q].argmax(1)],
              "goalkeeper_direction": np.array(GK)[PG[Q].argmax(1)], "goal_outcome": "goal"}) \
    .to_csv(f"{OUT}/submission_F.csv", index=False)
""")

notebook(cells, "q4_pose.ipynb", gpu=True)


# =============================================================================================== q4_diagnose
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Q4 · Diagnostic — where the stack loses the kick direction

Most leaderboard teams score 0.75–0.84 while our best stack sits at 0.71, and nearly all of the gap is the kick direction. This notebook looks for where the missing signal is. Nothing is trained except the second-level stack, recomputed exactly as in step 5 for the best candidate (B1b + B2 + D2 + D3 + F). CPU only.

Inputs: the outputs of **q4_extract** (`q4_clips.csv`, `q4_tracks.pkl`, `q4_crops.pkl`, `vj_pool.npy`), **q4_train** (`q4_probs.npz`), the kicker-crop VideoMAE runs **D2** and **D3**, and **q4_pose** (model **F**).

1. Accuracy by label, camera geometry, player size, frame rate, outcome, source and confidence.
2. Contact sheets of the last frames for confidently wrong and confidently right clips.
3. Private clips with a near-identical public clip (the same penalty in two compilations).
""")

code(r"""
import os, glob, pickle, warnings
import numpy as np, pandas as pd, cv2, matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("q4_out")
os.makedirs(OUT, exist_ok=True)


def find_one(name, roots=("/kaggle/input", "/kaggle/working", "/content", ".")):
    for root in roots:
        hits = sorted(glob.glob(os.path.join(root, "**", name), recursive=True), key=len)
        if hits:
            return hits[0]
    return None


C = pd.read_csv(find_one("q4_clips.csv"))
N = len(C)
KICK, GK = ["left", "middle", "right"], ["left", "stands in the middle", "right"]
pub = C["split"].eq("public").values
P, Q = np.where(pub)[0], np.where(~pub)[0]
yk = C["kick_direction"].map({k: i for i, k in enumerate(KICK)}).values
yg = C["goalkeeper_direction"].map({k: i for i, k in enumerate(GK)}).values
foot = np.where(C["preferred_foot"].eq("right"), 1.0, -1.0)
natural = np.where(foot > 0, 0, 2)
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)       # identical to steps 2-5
FOLDS = [(P[a], P[b]) for a, b in sgkf.split(P, yk[P], C["source_id"].values[P])]


def aligned(path):
    z = np.load(path, allow_pickle=True)
    order = pd.Series(np.arange(len(z["clip"])), index=z["clip"]).reindex(C["clip"]).values
    return {k: z[k][order] for k in z.files if k != "clip"}


M = {}
z = aligned(find_one("q4_probs.npz"))
for key in ("A", "B1", "B1b", "B2"):
    M[key] = (z[f"{key}_kick"], z[f"{key}_keeper"])
for fn, key in (("q4_ft_probs.npz", "D"), ("q4_ft2_probs.npz", "D2"), ("q4_ft3_probs.npz", "D3"),
                ("q4_fullvid_probs.npz", "E"), ("q4_pose_probs.npz", "F")):
    path = find_one(fn)
    if path:
        z = aligned(path)
        M[key] = (z["kick"], z["keeper"])


def full3(model, X):
    p = np.zeros((len(X), 3))
    p[:, model.classes_.astype(int)] = model.predict_proba(X)
    return p


def stack(names, C_reg=0.5):                        # identical to step 5
    out = []
    for k, y in ((0, yk), (1, yg)):
        X = np.concatenate([np.log(M[n][k] + 1e-4) for n in names] + [foot[:, None]], 1)
        p = np.zeros((N, 3))
        for tr, va in FOLDS:
            p[va] = full3(LogisticRegression(C=C_reg, max_iter=3000).fit(X[tr], y[tr].astype(int)), X[va])
        p[Q] = full3(LogisticRegression(C=C_reg, max_iter=3000).fit(X[P], y[P].astype(int)), X[Q])
        out.append(p)
    return tuple(out)


BEST = [n for n in ("B1b", "B2", "D2", "D3", "F") if n in M]
PK, PG = stack(BEST)
ok_k, ok_g = PK.argmax(1) == yk, PG.argmax(1) == yg
print(f"base models: {list(M)} | stack {' + '.join(BEST)}: kick {ok_k[P].mean():.4f}, keeper {ok_g[P].mean():.4f} "
      f"(educated guess: kick {(natural == yk)[P].mean():.4f})")
for n in M:
    print(f"  {n:4s} alone: kick {(M[n][0][P].argmax(1) == yk[P]).mean():.3f}, "
          f"keeper {(M[n][1][P].argmax(1) == yg[P]).mean():.3f}")
""")

md(r"""
## 1. Where the kick is lost

Camera geometry comes from the tracked boxes at the latest grid frame where each player was found. `dx` is the keeper's horizontal offset from the kicker as a fraction of the frame width: a side-on broadcast shot has |dx| ≥ 0.2, a shot from behind the kicker or behind the goal |dx| < 0.08. `k_h` is the kicker's height in pixels at 720p. `lift` is the kick accuracy minus the educated guess on the same clips.
""")

code(r"""
with open(find_one("q4_tracks.pkl"), "rb") as fh:
    TR = pickle.load(fh)
T, DT = TR["T"], TR["DT"]


def last_box(i, role):
    D_, tr = TR["dets"][i], TR["tracks"][i][role]
    for t in range(T - 1, -1, -1):
        if tr[t] is not None:
            return D_[t]["boxes"][tr[t]]
    return None


rows = []
for i in range(N):
    W, H = float(C["W"].iloc[i]), float(C["H"].iloc[i])
    kb, gb = last_box(i, "kicker"), last_box(i, "keeper")
    r = dict(k_h=np.nan, dx=np.nan, dy=np.nan)
    if kb is not None:
        r["k_h"] = (kb[3] - kb[1]) / H * 720
    if kb is not None and gb is not None:
        r["dx"] = ((gb[0] + gb[2]) - (kb[0] + kb[2])) / 2 / W
        r["dy"] = ((gb[1] + gb[3]) - (kb[1] + kb[3])) / 2 / H
    rows.append(r)
G = pd.DataFrame(rows)
G["view"] = np.select([G.dx.isna(), G.dx.abs() >= 0.2, G.dx.abs() < 0.08], ["unknown", "side-on", "behind/front"], "oblique")
D = C.join(G).assign(ok_k=ok_k, ok_g=ok_g, guess=natural == yk, conf=PK.max(1), pred=np.array(KICK)[PK.argmax(1)])
D = D[pub].copy()
D["fps_bin"] = pd.cut(D["fps"], [0, 26, 31, 51, 61], labels=["~25", "~30", "~50", "~60"])
D["dur_bin"] = pd.qcut(D["duration"], 4, duplicates="drop")
D["k_h_bin"] = pd.qcut(D["k_h"], 5, duplicates="drop")
D["conf_bin"] = pd.qcut(D["conf"], 5, duplicates="drop")


def table(by, data=None, min_n=10):
    data = D if data is None else data
    t = data.groupby(by, observed=True).agg(n=("ok_k", "size"), kick=("ok_k", "mean"), guess=("guess", "mean"),
                                            keeper=("ok_g", "mean"))
    t["lift"] = t["kick"] - t["guess"]
    return t[t["n"] >= min_n].round(3)


print("kick: rows = truth, columns = prediction")
print(pd.crosstab(D["kick_direction"], D["pred"], margins=True), "\n")
for col in ("view", "k_h_bin", "fps_bin", "resolution", "dur_bin", "preferred_foot", "gender", "outcome_detail", "conf_bin"):
    print(table(col).to_string(), "\n")
""")

code(r"""
S = table("source_id", min_n=5).sort_values("kick")
S["view"] = D.groupby("source_id")["view"].agg(lambda v: v.value_counts().index[0]).reindex(S.index).values
print(f"{len(S)} public sources with >= 5 clips | kick accuracy per source: median {S['kick'].median():.3f}, "
      f"{(S['lift'] < 0).mean():.0%} of sources below the educated guess")
print("worst sources\n", S.head(10).to_string(), "\n")
print("best sources\n", S.tail(10).to_string(), "\n")
print("per-source kick accuracy by the source's main camera view")
print(S.groupby("view")["kick"].describe().round(3).to_string())
""")

md(r"""
## 2. The last frames: confidently wrong vs confidently right

Each row: the scene view at the last frame, the kicker view 0.24, 0.12 and 0.04 s before the end and at the last frame, and the keeper view at the last frame. All are the 256×256 crops of step 1 (end-aligned 25 Hz grid). One clip per source, so a single shoot-out cannot fill a sheet.
""")

code(r"""
with open(find_one("q4_crops.pkl"), "rb") as fh:
    CROPS = pickle.load(fh)
dec = lambda b: cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
TIMES = (T - 7, T - 4, T - 2, T - 1)


def pick(mask, n):
    return D[mask].sort_values("conf", ascending=False).drop_duplicates("source_id").index[:n].tolist()


def sheet(idx, title, fn):
    cols = len(TIMES) + 2
    fig, axes = plt.subplots(len(idx), cols, figsize=(2.2 * cols, 2.5 * len(idx)), squeeze=False)
    for row, i in zip(axes, idx):
        ims = [dec(CROPS[i][0][T - 1])] + [dec(CROPS[i][1][t]) for t in TIMES] + [dec(CROPS[i][2][T - 1])]
        heads = ["scene"] + [f"kicker {DT * (t - T + 1):+.2f} s" for t in TIMES] + ["keeper"]
        for ax, im, h in zip(row, ims, heads):
            ax.imshow(im)
            ax.set_title(h, fontsize=7)
            ax.set_xticks([])
            ax.set_yticks([])
        r = C.iloc[i]
        row[0].set_ylabel(f"{r['clip']} {r['source_id']}\n{r['fps']:.0f} fps, {r['preferred_foot']} foot, {D.loc[i, 'view']}\n"
                          f"truth: {r['kick_direction']} / {r['goalkeeper_direction']}\n"
                          f"pred: {KICK[PK[i].argmax()]} ({PK[i].max():.2f}) / {GK[PG[i].argmax()]}", fontsize=7)
    fig.suptitle(title, fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{OUT}/{fn}", dpi=80)
    plt.show()


wrong, right = pick(~D["ok_k"], 12), pick(D["ok_k"], 12)
sheet(wrong[:6], "confidently WRONG kick predictions (1/2)", "diag_wrong_1.png")
sheet(wrong[6:], "confidently WRONG kick predictions (2/2)", "diag_wrong_2.png")
sheet(right[:6], "confidently RIGHT kick predictions (1/2)", "diag_right_1.png")
sheet(right[6:], "confidently RIGHT kick predictions (2/2)", "diag_right_2.png")
""")

md(r"""
## 3. The same penalty in two compilations

For every private clip, the most similar public clip by the V-JEPA 2 scene vector (cosine). To see what a similarity near 1 means, the same search is run between public clips of *different* sources, where both labels are known.
""")

code(r"""
V = np.load(find_one("vj_pool.npy")).astype(np.float32)[:, 0]          # scene view (1 kicker, 2 keeper, 3-5 mirrors)
V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-8
S_qp = V[Q] @ V[P].T
j = S_qp.argmax(1)
TW = pd.DataFrame(dict(private=C["clip"].values[Q], src=C["source_id"].values[Q], public=C["clip"].values[P[j]],
                       public_src=C["source_id"].values[P[j]], sim=S_qp.max(1),
                       twin_kick=C["kick_direction"].values[P[j]], twin_keeper=C["goalkeeper_direction"].values[P[j]],
                       our_kick=np.array(KICK)[PK[Q].argmax(1)], our_keeper=np.array(GK)[PG[Q].argmax(1)]))
TW = TW.sort_values("sim", ascending=False)
for th in (0.999, 0.995, 0.99, 0.98):
    print(f"private clips with a public twin >= {th}: {(TW.sim >= th).sum()}")
print(TW.head(15).to_string(index=False), "\n")

S_pp = V[P] @ V[P].T
src = C["source_id"].values[P]
S_pp[src[:, None] == src[None, :]] = -1                                # other sources only
k, sim_p = S_pp.argmax(1), S_pp.max(1)
for th in (0.999, 0.995, 0.99, 0.98):
    m = sim_p >= th
    agree = f", same kick label {np.mean(yk[P][m] == yk[P][k][m]):.2f}" if m.any() else ""
    print(f"public clips with a different-source twin >= {th}: {m.sum()}{agree}")
TW.to_csv(f"{OUT}/diag_twins.csv", index=False)

idx_of = {c: i for i, c in enumerate(C["clip"])}
top = TW.head(6)
fig, axes = plt.subplots(len(top), 4, figsize=(9, 2.4 * len(top)), squeeze=False)
for row, (_, r) in zip(axes, top.iterrows()):
    a, b = idx_of[r["private"]], idx_of[r["public"]]
    for ax, (i, v, h) in zip(row, ((a, 0, "private scene"), (b, 0, "public twin scene"),
                                   (a, 1, "private kicker"), (b, 1, "public twin kicker"))):
        ax.imshow(dec(CROPS[i][v][T - 1]))
        ax.set_title(h, fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
    row[0].set_ylabel(f"{r['private']} -> {r['public']}\nsim {r['sim']:.4f}\n"
                      f"twin: {r['twin_kick']} / {r['twin_keeper']}\nours: {r['our_kick']}", fontsize=7)
plt.tight_layout()
plt.savefig(f"{OUT}/diag_twins.png", dpi=80)
plt.show()
""")

md(r"""
## 4. Does the camera side matter? Canonical orientation vs mirror augmentation

In a side-on shot the kicker's left is the far side of the pitch when the goal is on the right of the image, and the near side when the goal is on the left. Every model so far is trained on each clip **and** its mirror image, so it has to learn that interaction; a linear probe trained that way can only learn rules that look the same in both orientations. The alternative: mirror every clip whose keeper is left of the kicker (|dx| > 0.08), so the goal is always on the right, train on that one orientation and swap the prediction back. Tested with the two linear V-JEPA probes of step 2 (B1, B1b) on the same folds, and for B1b also with only the last 2 or 4 token time steps (0.16 / 0.32 s; the encoder attends across the whole 0.64 s, so this is only a rough window test).
""")

code(r"""
from sklearn.preprocessing import StandardScaler
FLIP = np.array([2, 1, 0])
TOK = np.load(find_one("vj_tok.npy"))           # (N, 6 views, 8 time x 2 x 2, 1024): scene, kicker, keeper, then mirrors
POOL = np.load(find_one("vj_pool.npy"))
LOGIT = np.load(find_one("vj_logits.npy"))
side = np.where(G["dx"].values < -0.08, -1, 1)  # -1: keeper (goal) left of the kicker -> mirror the clip
D["goal_side"] = np.select([D["dx"] < -0.08, D["dx"] > 0.08], ["left", "right"], "centre/unknown")
print(f"goal right of the kicker in {np.mean(G['dx'].values[P] > 0.08):.1%} of public clips, "
      f"left in {np.mean(G['dx'].values[P] < -0.08):.1%}")
print("current stack by goal side\n", table("goal_side").to_string(), "\n")


def feats(kind, idx, mirror, steps=8):
    v = slice(3, 6) if mirror else slice(0, 3)
    if kind == "B1":
        return np.concatenate([POOL[idx, v].reshape(len(idx), -1), LOGIT[idx, v].reshape(len(idx), -1)], 1).astype(np.float32)
    tok = TOK[idx, v].astype(np.float32).reshape(len(idx), 3, 8, 4, -1)[:, :, 8 - steps:]
    a = 2 if steps >= 4 else 1                  # motion = last a steps minus first a steps, as in B1b
    motion = tok[:, :, -a:].mean((2, 3)) - tok[:, :, :a].mean((2, 3))
    return np.concatenate([tok.mean((2, 3)).reshape(len(idx), -1), motion.reshape(len(idx), -1)], 1)


def canon(kind, idx, steps):
    m = side[idx] < 0
    X = feats(kind, idx, False, steps)
    if m.any():
        X[m] = feats(kind, idx[m], True, steps)
    return np.concatenate([X, np.where(m, -foot[idx], foot[idx])[:, None]], 1), m


def run(kind, canonical, steps=8):
    C_reg = 0.02 if kind == "B1" else 0.01      # as in step 2
    pk, pg = np.zeros((N, 3)), np.zeros((N, 3))
    for tr, va in FOLDS:
        if canonical:
            Xtr, mtr = canon(kind, tr, steps)
            Xva, mva = canon(kind, va, steps)
            sc = StandardScaler().fit(Xtr)
            for y, p in ((yk, pk), (yg, pg)):
                lab = np.where(mtr, FLIP[y[tr].astype(int)], y[tr].astype(int))
                q = full3(LogisticRegression(C=C_reg, max_iter=3000).fit(sc.transform(Xtr), lab), sc.transform(Xva))
                p[va] = np.where(mva[:, None], q[:, FLIP], q)
        else:
            Xo = np.concatenate([feats(kind, tr, False, steps), foot[tr][:, None]], 1)
            Xm = np.concatenate([feats(kind, tr, True, steps), -foot[tr][:, None]], 1)
            sc = StandardScaler().fit(np.concatenate([Xo, Xm]))
            X = sc.transform(np.concatenate([Xo, Xm]))
            Vo = sc.transform(np.concatenate([feats(kind, va, False, steps), foot[va][:, None]], 1))
            Vm = sc.transform(np.concatenate([feats(kind, va, True, steps), -foot[va][:, None]], 1))
            for y, p in ((yk, pk), (yg, pg)):
                lab = np.concatenate([y[tr], FLIP[y[tr].astype(int)]]).astype(int)
                m = LogisticRegression(C=C_reg, max_iter=3000).fit(X, lab)
                p[va] = (full3(m, Vo) + full3(m, Vm)[:, FLIP]) / 2
    return (pk[P].argmax(1) == yk[P]).mean(), (pg[P].argmax(1) == yg[P]).mean()


rows = []
for kind, canonical, steps in (("B1", False, 8), ("B1", True, 8), ("B1b", False, 8), ("B1b", True, 8),
                               ("B1b", True, 4), ("B1b", True, 2)):
    ak, ag = run(kind, canonical, steps)
    rows.append(dict(model=kind, orientation="canonical" if canonical else "mirror-augmented",
                     window=f"last {0.08 * steps:.2f} s", kick=round(ak, 3), keeper=round(ag, 3),
                     score=round(0.7 * ak + 0.3 * ag, 4)))
    print(rows[-1], flush=True)
print(pd.DataFrame(rows).to_string(index=False))
""")

notebook(cells, "q4_diagnose.ipynb", gpu=False)


# =============================================================================================== q4_pose2
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Q4 · Step 7 — skeletons the TA's way: camera motion removed, one orientation

Model F (step 6) gives the GRU each player's position in raw image pixels, so a camera pan or zoom just before the kick makes the goalkeeper look as if he moves when he does not. This step follows the TA's tracking notebook:

1. **Camera motion removed.** Corners on the background (boards, stands, goal, pitch lines; both players and any letterbox bars masked out) are followed into the next frame with pyramidal Lucas–Kanade, and a RANSAC homography is fitted for every pair of frames over the last 2 s (Lecture 7 + Lecture 3). Chaining them maps every frame into the coordinates of the last frame. A step that moves the frame corners by more than a quarter of the width (a cut) is replaced by the identity.
2. **One orientation.** Every clip whose goalkeeper is left of the kicker is mirrored, so the goal is always on the right of the image and the kicker's right is always the far side of the pitch. Its labels and foot are swapped, and the prediction is swapped back.
3. **The TA's motion features** next to each player's 17 joints: camera-corrected ground position (bottom-centre of the box) and size, speed, lean (hips minus ankles) and stride (ankle spread), plus the camera's own pan and zoom.
4. **Normalised** with the training fold's statistics, then the bidirectional GRU of step 6.

Two variants are trained and saved: **F2** (one orientation) and **F2m** (mirror augmentation as in step 6, same features).

Inputs: the competition data, **q4_extract** (`q4_clips.csv`) and **q4_pose** (`q4_pose_kp.npz`: the skeletons of step 6, so nothing is detected again). Output: `q4_pose2_probs.npz`, `q4_pose2m_probs.npz`. GPU T4, about 30 min. In the editor it runs on 48 clips as a smoke test.
""")

code(r"""
import os, glob, time, warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
warnings.filterwarnings("ignore")
cv2.setNumThreads(1)                                 # clips run in parallel threads instead
RUN_TYPE = os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "")
SMOKE = os.environ.get("Q4_SMOKE", "1" if RUN_TYPE == "Interactive" else "0") == "1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("q4_out")
os.makedirs(OUT, exist_ok=True)


def find_one(name, roots=("/kaggle/input", "/kaggle/working", "/content", ".")):
    for root in roots:
        hits = sorted(glob.glob(os.path.join(root, "**", name), recursive=True), key=len)
        if hits:
            return hits[0]
    raise FileNotFoundError(name)


C = pd.read_csv(find_one("q4_clips.csv"))
N = len(C)
KICK, GK = ["left", "middle", "right"], ["left", "stands in the middle", "right"]
FLIP = np.array([2, 1, 0])
FLIP_KP = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15])
pub = C["split"].eq("public").values
P, Q = np.where(pub)[0], np.where(~pub)[0]
yk = C["kick_direction"].map({k: i for i, k in enumerate(KICK)}).fillna(-1).astype(int).values
yg = C["goalkeeper_direction"].map({k: i for i, k in enumerate(GK)}).fillna(-1).astype(int).values
foot = np.where(C["preferred_foot"].eq("right"), 1.0, -1.0).astype(np.float32)
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)       # identical to the other steps
FOLDS = [(P[a], P[b]) for a, b in sgkf.split(P, yk[P].astype(float), C["source_id"].values[P])]

z = np.load(find_one("q4_pose_kp.npz"), allow_pickle=True)
order = pd.Series(np.arange(len(z["clip"])), index=z["clip"]).reindex(C["clip"]).values
KP, BX, MISS, VALID = z["kp"][order], z["boxes"][order], z["miss"][order], z["valid"][order]
T2, DT2 = KP.shape[2], 0.05                          # the 40-frame, 20 Hz grid of step 6
PUB_DIR = os.path.dirname(find_one(C["clip"].iloc[P[0]]))
PRIV_DIR = os.path.dirname(find_one(C["clip"].iloc[Q[0]]))
PATHS = [f"{PUB_DIR if p else PRIV_DIR}/{c}" for p, c in zip(pub, C["clip"])]
TODO = list(range(N)) if not SMOKE else list(P[:40]) + list(Q[:8])
print(f"{len(TODO)} clips | {DEVICE} | mode {'SMOKE' if SMOKE else 'FULL'} | skeletons {KP.shape}")
""")

md(r"""
## 1. Camera motion over the last 2 s
""")

code(r"""
def read_window(path, fps_meta):                     # identical to step 6: the frames the skeletons come from
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or fps_meta
    buf = deque(maxlen=int(np.ceil(2.1 * max(fps, fps_meta, 25))) + 4)
    ts, n = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        buf.append((n, f))
        n += 1
    cap.release()
    if n == 0:
        return None
    ts = np.asarray(ts)
    if n < 2 or not np.all(np.diff(ts) > 0):
        ts = np.arange(n) / fps_meta
    ts = ts - ts[0]
    grid = ts[-1] - DT2 * np.arange(T2)[::-1]
    idx = np.maximum(np.abs(ts[None, :] - grid[:, None]).argmin(1), buf[0][0])
    return [buf[j - buf[0][0]][1] for j in idx]


S = 0.5                                              # homographies are fitted at half resolution
SM, SI = np.diag([S, S, 1.0]), np.diag([1 / S, 1 / S, 1.0])


def sane(Hm, w, h):                                  # a step between frames 0.05 s apart cannot move the view far
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    return np.abs(cv2.perspectiveTransform(c, Hm).reshape(-1, 2) - c.reshape(-1, 2)).max() < 0.25 * w


def camera(i):
    # (T2, 3, 3): maps frame t into the last frame; (T2,): RANSAC inliers of the step t -> t+1 (0 = identity used)
    H_ref = np.tile(np.eye(3), (T2, 1, 1))
    inl = np.zeros(T2, np.int32)
    frames = read_window(PATHS[i], float(C["fps"].iloc[i]))
    if frames is None:
        return H_ref, inl
    cache, gray = {}, []                             # repeated frames share one grayscale array
    for f in frames:
        if id(f) not in cache:
            cache[id(f)] = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None, fx=S, fy=S, interpolation=cv2.INTER_AREA)
        gray.append(cache[id(f)])
    h, w = gray[0].shape
    base = np.zeros((h, w), np.uint8)
    base[np.ix_(gray[-1].mean(1) > 12, gray[-1].mean(0) > 12)] = 255       # letterbox bars stay out
    steps = []
    for t in range(T2 - 1):
        Hs = np.eye(3)
        if gray[t] is not gray[t + 1]:               # frames before the clip start repeat the first frame
            mask = base.copy()
            for p in range(2):
                for b in (BX[i, p, t], BX[i, p, t + 1]):
                    if np.isfinite(b[0]):
                        m = 0.3 * (b[3] - b[1])
                        x0, y0, x1, y1 = (int(max(v * S, 0)) for v in (b[0] - m, b[1] - m, b[2] + m, b[3] + m))
                        mask[y0:y1, x0:x1] = 0
            p0 = cv2.goodFeaturesToTrack(gray[t], maxCorners=600, qualityLevel=0.01, minDistance=7, mask=mask)
            if p0 is not None and len(p0) >= 12:
                p1, ok, _ = cv2.calcOpticalFlowPyrLK(gray[t], gray[t + 1], p0, None, winSize=(21, 21), maxLevel=3)
                ok = ok.ravel() == 1
                if ok.sum() >= 12:
                    Hm, inm = cv2.findHomography(p0[ok], p1[ok], cv2.RANSAC, 1.5)
                    if Hm is not None and inm.sum() >= 12 and sane(Hm, w, h):
                        Hs, inl[t] = Hm, int(inm.sum())
        steps.append(SI @ Hs @ SM)                   # the same step at full resolution
    for t in range(T2 - 2, -1, -1):
        H_ref[t] = H_ref[t + 1] @ steps[t]
    return H_ref, inl


HREF = np.tile(np.eye(3), (N, T2, 1, 1))
INL = np.zeros((N, T2), np.int32)
t0 = time.time()
with ThreadPoolExecutor(4) as ex:
    for k, (i, (Hr, il)) in enumerate(zip(TODO, ex.map(camera, TODO))):
        HREF[i], INL[i] = Hr, il
        if (k + 1) % 200 == 0 or k + 1 == len(TODO):
            print(f"camera motion: {k + 1}/{len(TODO)} clips, {(time.time() - t0) / 60:.1f} min", flush=True)
""")

md(r"""
## 2. Features: joints, camera-corrected positions and the TA's motion cues
""")

code(r"""
def warp(pts, Hm):                                   # (..., 2) pixel points through a homography
    p = np.concatenate([pts, np.ones(pts.shape[:-1] + (1,))], -1) @ Hm.T
    return p[..., :2] / p[..., 2:3]


GEO = []                                             # per clip: kicker scale, ground paths, camera pan / zoom
for i in range(N):
    B = BX[i].astype(np.float64)
    hgt = B[..., 3] - B[..., 1]
    cx = (B[..., 0] + B[..., 2]) / 2
    feet = np.stack([cx, B[..., 3]], -1)             # bottom-centre of the box: where the player meets the ground
    heads = np.stack([cx, B[..., 1]], -1)
    gfeet = np.stack([warp(feet[:, t], HREF[i, t]) for t in range(T2)], 1)     # (2, T2, 2) in last-frame pixels
    gheads = np.stack([warp(heads[:, t], HREF[i, t]) for t in range(T2)], 1)
    s = np.nanmedian(hgt[0, -16:]) if np.isfinite(hgt[0, -16:]).any() else (np.nanmedian(hgt) if np.isfinite(hgt).any() else 100.0)
    ref = gfeet[0, -1] if np.isfinite(gfeet[0, -1]).all() else np.nanmean(gfeet.reshape(-1, 2), 0)
    W, H = float(C["W"].iloc[i]), float(C["H"].iloc[i])
    cen = np.stack([warp(np.array([W / 2, H / 2]), HREF[i, t]) for t in range(T2)])
    zoom = np.array([np.sqrt(abs(np.linalg.det(HREF[i, t][:2, :2] / HREF[i, t][2, 2]))) for t in range(T2)])
    raw_side = cx[1, -1] - cx[0, -1] if np.isfinite(cx[:, -1]).all() else 0.0
    GEO.append(dict(s=s, pos=(gfeet - ref) / s, size=np.linalg.norm(gfeet - gheads, axis=-1) / s,
                    raw=(feet - feet[0, -1]) / s, pan=(cen - cen[-1]) / s, zoom=np.log(np.maximum(zoom, 1e-3)),
                    side=-1 if raw_side < -0.08 * W else 1))
SIDE = np.array([g["side"] for g in GEO])


def features(i, mirror=False):
    g, kp, B = GEO[i], KP[i], BX[i].astype(np.float64)
    hgt = B[..., 3] - B[..., 1]
    hh = np.where(np.isfinite(hgt) & (hgt > 1), hgt, g["s"])[..., None]
    x = (kp[..., 0] - np.nan_to_num((B[..., 0] + B[..., 2]) / 2)[..., None]) / hh
    y = (kp[..., 1] - np.nan_to_num((B[..., 1] + B[..., 3]) / 2)[..., None]) / hh
    conf, pos, pan = kp[..., 2], g["pos"].copy(), g["pan"].copy()
    if mirror:
        x, y, conf = -x[..., FLIP_KP], y[..., FLIP_KP], conf[..., FLIP_KP]
        pos[..., 0], pan[:, 0] = -pos[..., 0], -pan[:, 0]
    speed = np.zeros((2, T2))
    speed[:, 1:] = np.linalg.norm(np.diff(pos, axis=1), axis=-1) / DT2
    speed[:, 0] = speed[:, 1]
    lean = (x[..., 11] + x[..., 12] - x[..., 15] - x[..., 16]) / 2   # hips minus ankles: weight shift
    stride = np.abs(x[..., 15] - x[..., 16])                         # ankle spread: steps and the plant foot
    per = np.concatenate([x, y, conf, pos, g["size"][..., None], (~MISS[i])[..., None],
                          speed[..., None], lean[..., None], stride[..., None]], -1)        # (2, T2, 58)
    per = np.nan_to_num(per) * (conf.max(-1, keepdims=True) > 0)
    cam = np.concatenate([pan, g["zoom"][:, None]], -1)                                  # (T2, 3)
    return np.nan_to_num(np.concatenate([per[0], per[1], cam], -1)).astype(np.float32)  # (T2, 119)


XS = np.stack([features(i) for i in range(N)])
XM = np.stack([features(i, True) for i in range(N)])
XC = np.where((SIDE < 0)[:, None, None], XM, XS)     # one orientation: the goal always right of the kicker
FC = np.where(SIDE < 0, -foot, foot).astype(np.float32)
YKC = np.where(SIDE < 0, FLIP[np.clip(yk, 0, 2)], yk)
YGC = np.where(SIDE < 0, FLIP[np.clip(yg, 0, 2)], yg)
MASK = VALID.copy()
MASK[~MASK.any(1)] = True

done = np.array(TODO)
pan6 = np.array([np.linalg.norm(GEO[i]["pan"][-13]) for i in done])          # camera shift over the last 0.6 s
kraw = np.array([np.linalg.norm(GEO[i]["raw"][1, -1] - GEO[i]["raw"][1, -13]) for i in done])
kcor = np.array([np.linalg.norm(GEO[i]["pos"][1, -1] - GEO[i]["pos"][1, -13]) for i in done])
print(f"homography steps fitted: {np.mean(INL[done, :-1] > 0):.1%} | median inliers {np.median(INL[done, :-1][INL[done, :-1] > 0]):.0f}")
print(f"camera shift over the last 0.6 s (kicker heights): median {np.nanmedian(pan6):.2f}, "
      f"> 0.5 in {np.nanmean(pan6 > 0.5):.1%} of clips, > 1 in {np.nanmean(pan6 > 1):.1%}")
print(f"keeper displacement over the last 0.6 s (kicker heights): raw pixels median {np.nanmedian(kraw):.2f}, "
      f"camera removed {np.nanmedian(kcor):.2f}")
print(f"goal right of the kicker: {np.mean(SIDE[done] > 0):.1%} | features per frame: {XS.shape[-1]}")

show = done[np.argsort(-np.nan_to_num(pan6))[:3]]
fig, axes = plt.subplots(1, 3, figsize=(15, 3.6), squeeze=False)
tt = DT2 * (np.arange(T2) - T2 + 1)
for ax, i in zip(axes[0], show):
    ax.plot(tt, GEO[i]["raw"][1, :, 0], "--", color="gray", label="keeper x, raw pixels")
    ax.plot(tt, GEO[i]["pos"][1, :, 0] - GEO[i]["pos"][1, -1, 0] + GEO[i]["raw"][1, -1, 0], color="tab:blue",
            label="keeper x, camera removed")
    ax.plot(tt, GEO[i]["pan"][:, 0], color="tab:orange", label="camera pan x")
    ax.set_title(f"{C['clip'].iloc[i]}: keeper {C['goalkeeper_direction'].iloc[i]}", fontsize=9)
    ax.set_xlabel("seconds before the end of the clip")
axes[0, 0].set_ylabel("kicker heights")
axes[0, 0].legend(fontsize=7)
plt.tight_layout()
plt.savefig(f"{OUT}/q4_camera_motion.png", dpi=80)
plt.show()
""")

md(r"""
## 3. GRU on the corrected skeletons: one orientation (F2) and mirror augmentation (F2m)
""")

code(r"""
class SeqNet(nn.Module):
    def __init__(self, d_in, d=128):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.GELU(), nn.Dropout(0.2))
        self.gru = nn.GRU(d, d, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.att = nn.Linear(2 * d, 1)
        self.foot = nn.Linear(1, 16)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * d + 16, 6))

    def forward(self, x, f, mask):
        h, _ = self.gru(self.inp(x))
        a = self.att(h).squeeze(-1).masked_fill(~mask, -1e4).softmax(1)
        o = self.head(torch.cat([(h * a[..., None]).sum(1), self.foot(f)], 1))
        return o[:, :3], o[:, 3:]


def fit_predict(tr, te, canonical, seeds=(0, 1, 2), epochs=60, bs=64, lr=2e-3):
    if canonical:
        Xtr, Ftr, Mtr, Ytk, Ytg = XC[tr], FC[tr], MASK[tr], YKC[tr], YGC[tr]
    else:
        Xtr, Ftr = np.concatenate([XS[tr], XM[tr]]), np.concatenate([foot[tr], -foot[tr]])
        Mtr = np.concatenate([MASK[tr], MASK[tr]])
        Ytk, Ytg = np.concatenate([yk[tr], FLIP[yk[tr]]]), np.concatenate([yg[tr], FLIP[yg[tr]]])
    mu, sd = Xtr[Mtr].mean(0), Xtr[Mtr].std(0) + 1e-6                   # training-fold statistics
    norm = lambda a: torch.from_numpy(((a - mu) / sd).astype(np.float32))
    X, Fo, Mk = norm(Xtr), torch.from_numpy(Ftr[:, None]), torch.from_numpy(Mtr)
    Yk, Yg = torch.from_numpy(Ytk.astype(np.int64)), torch.from_numpy(Ytg.astype(np.int64))
    tests = [(XC[te], FC[te], SIDE[te] < 0)] if canonical else \
        [(XS[te], foot[te], np.zeros(len(te), bool)), (XM[te], -foot[te], np.ones(len(te), bool))]
    pk, pg = np.zeros((len(te), 3)), np.zeros((len(te), 3))
    for seed in seeds:
        torch.manual_seed(seed)
        m = SeqNet(X.shape[-1]).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.05)
        steps = epochs * int(np.ceil(len(X) / bs))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
        m.train()
        for ep in range(epochs):
            perm = torch.randperm(len(X))
            for s in range(0, len(X), bs):
                b = perm[s:s + bs]
                x = X[b].to(DEVICE)
                lk, lg = m(x + 0.05 * torch.randn_like(x), Fo[b].to(DEVICE), Mk[b].to(DEVICE))
                loss = 0.7 * F.cross_entropy(lk, Yk[b].to(DEVICE), label_smoothing=0.1) \
                    + 0.3 * F.cross_entropy(lg, Yg[b].to(DEVICE), label_smoothing=0.1)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        m.eval()
        with torch.no_grad():
            for Xt, f, back in tests:
                a, b = m(norm(Xt).to(DEVICE), torch.from_numpy(f[:, None].astype(np.float32)).to(DEVICE),
                         torch.from_numpy(MASK[te]).to(DEVICE))
                a, b = a.softmax(1).cpu().numpy(), b.softmax(1).cpu().numpy()
                a[back], b[back] = a[back][:, FLIP], b[back][:, FLIP]          # back to the clip's own orientation
                pk += a
                pg += b
    return pk / pk.sum(1, keepdims=True), pg / pg.sum(1, keepdims=True)


use = set(TODO)
trp, tq = np.array([i for i in P if i in use]), np.array([i for i in Q if i in use])
for name, canonical, fn in (("F2", True, "q4_pose2_probs.npz"), ("F2m", False, "q4_pose2m_probs.npz")):
    PK, PG = np.zeros((N, 3)), np.zeros((N, 3))
    t0 = time.time()
    for f, (tr, va) in enumerate(FOLDS):
        tr, va = np.array([i for i in tr if i in use]), np.array([i for i in va if i in use])
        if len(va) == 0 or len(tr) < 8:
            continue
        PK[va], PG[va] = fit_predict(tr, va, canonical)
        ak, ag = (PK[va].argmax(1) == yk[va]).mean(), (PG[va].argmax(1) == yg[va]).mean()
        print(f"{name} fold {f + 1}: kick {ak:.3f}, keeper {ag:.3f}, score {0.7 * ak + 0.3 * ag:.4f}", flush=True)
    PK[tq], PG[tq] = fit_predict(trp, tq, canonical)
    ak, ag = (PK[trp].argmax(1) == yk[trp]).mean(), (PG[trp].argmax(1) == yg[trp]).mean()
    print(f"{name} out-of-fold: kick {ak:.4f}, keeper {ag:.4f}, score {0.7 * ak + 0.3 * ag:.4f} on {len(trp)} clips "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    np.savez_compressed(f"{OUT}/{fn}", clip=C["clip"].values, kick=PK, keeper=PG)
    if canonical:
        pd.DataFrame({"clip": C["clip"].values[Q], "kick_direction": np.array(KICK)[PK[Q].argmax(1)],
                      "goalkeeper_direction": np.array(GK)[PG[Q].argmax(1)], "goal_outcome": "goal"}) \
            .to_csv(f"{OUT}/submission_F2.csv", index=False)
""")

notebook(cells, "q4_pose2.ipynb", gpu=True)

# F3: F2m plus the kicker's feet (heels and toes, RTMW whole-body keypoints) over the last 0.6 s. Runs on a CPU.
cells = copy.deepcopy(cells)
cells[0] = nbf.v4.new_markdown_cell(r"""
# Q4 · Step 9 — F3: the F2m skeletons plus the kicker's feet

The TA's tracking notebook lists the kicker's cues as run-up angle, **plant foot** and hips. COCO's 17 joints stop at the ankles, so step 7 cannot see which way a foot points. Here **RTMW** (`rtmlib`, ONNX, COCO-WholeBody: 133 keypoints including big toe, small toe and heel of each foot) runs on the kicker's box in each of the last 12 frames (0.6 s). Per frame the GRU of step 7 gets 22 more numbers: the six foot points relative to the box centre (in box heights), their scores, and the heel → big-toe vector of each foot. A mirror image negates x and swaps the left and right foot.

Everything else is step 7's F2m (camera motion removed, mirror augmentation, the TA's motion features). Inputs: the competition data, **q4_extract** (`q4_clips.csv`) and **q4_pose** (`q4_pose_kp.npz`). Output: `q4_pose3_probs.npz` (model **F3**) and `q4_feet_camera.npz` (feet and homographies, for reuse). CPU only, about 1.5 h. In the editor it runs on 48 clips as a smoke test.
""".strip())
for c in cells:
    if c.cell_type != "code":
        continue
    s = c.source
    if "skeletons {KP.shape}" in s:                  # setup: RTMW whole-body pose (ONNX on the CPU)
        s += r"""
NF = 12                                              # the kicker's feet over the last 0.6 s (12 frames at 20 Hz)
FLIP_FEET = np.array([3, 4, 5, 0, 1, 2])             # left big toe, small toe, heel <-> right
try:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rtmlib", "onnxruntime"], check=True)
    from rtmlib import Wholebody
    POSE = Wholebody(mode="balanced", backend="onnxruntime", device="cpu").pose_model    # RTMW-x, 256 x 192
except Exception as e:
    POSE = None
    print("RTMW unavailable, feet left empty:", repr(e))"""
    if "def camera(i):" in s:
        s = s.replace("    if frames is None:\n        return H_ref, inl",
                      "    if frames is None:\n        return H_ref, inl, np.zeros((NF, 6, 3), np.float32)")
        s = s.replace("        H_ref[t] = H_ref[t + 1] @ steps[t]\n    return H_ref, inl", r"""        H_ref[t] = H_ref[t + 1] @ steps[t]
    feet = np.zeros((NF, 6, 3), np.float32)          # the kicker's heels and toes (x, y, score) in frame pixels
    for k, t in enumerate(range(T2 - NF, T2)):
        b = BX[i, 0, t]
        if POSE is not None and np.isfinite(b[0]):
            kp, sc = POSE(frames[t], bboxes=[[float(v) for v in b]])
            feet[k, :, :2], feet[k, :, 2] = kp[0, 17:23], sc[0, 17:23]
    return H_ref, inl, feet""")
        s = s.replace("INL = np.zeros((N, T2), np.int32)", "INL = np.zeros((N, T2), np.int32)\nFEET = np.zeros((N, NF, 6, 3), np.float32)")
        s = s.replace("    for k, (i, (Hr, il)) in enumerate(zip(TODO, ex.map(camera, TODO))):\n        HREF[i], INL[i] = Hr, il",
                      "    for k, (i, (Hr, il, ft)) in enumerate(zip(TODO, ex.map(camera, TODO))):\n        HREF[i], INL[i], FEET[i] = Hr, il, ft")
        s = s.replace("camera motion: {k + 1}", "camera motion + feet: {k + 1}")
        s += r"""
np.savez_compressed(f"{OUT}/q4_feet_camera.npz", clip=C["clip"].values, feet=FEET, href=HREF.astype(np.float32), inl=INL)
fsc = FEET[TODO][..., 2]
print(f"kicker's feet, last 0.6 s: mean RTMW score {fsc.mean():.2f}, frames with a foot point scored > 0.3: "
      f"{np.mean(fsc.max(-1) > 0.3):.1%}")"""
    if "def features(i, mirror=False):" in s:
        s = s.replace("""    return np.nan_to_num(np.concatenate([per[0], per[1], cam], -1)).astype(np.float32)  # (T2, 119)""", r"""    fb = B[0, T2 - NF:]                                                                  # the kicker's feet
    fh = np.where(np.isfinite(fb[:, 3] - fb[:, 1]) & (fb[:, 3] - fb[:, 1] > 1), fb[:, 3] - fb[:, 1], g["s"])[:, None]
    fx = (FEET[i][..., 0] - np.nan_to_num((fb[:, 0] + fb[:, 2]) / 2)[:, None]) / fh
    fy = (FEET[i][..., 1] - np.nan_to_num((fb[:, 1] + fb[:, 3]) / 2)[:, None]) / fh
    fs = FEET[i][..., 2]
    if mirror:
        fx, fy, fs = -fx[:, FLIP_FEET], fy[:, FLIP_FEET], fs[:, FLIP_FEET]
    vec = np.stack([fx[:, 0] - fx[:, 2], fy[:, 0] - fy[:, 2], fx[:, 3] - fx[:, 5], fy[:, 3] - fy[:, 5]], 1)  # heel -> big toe
    ft = np.zeros((T2, 22))
    ft[T2 - NF:] = np.concatenate([fx, fy, fs, vec], 1) * (fs.max(1, keepdims=True) > 0)
    return np.nan_to_num(np.concatenate([per[0], per[1], cam, ft], -1)).astype(np.float32)  # (T2, 141)""")
    s = s.replace("""for name, canonical, fn in (("F2", True, "q4_pose2_probs.npz"), ("F2m", False, "q4_pose2m_probs.npz")):""",
                  """for name, canonical, fn in (("F3", False, "q4_pose3_probs.npz"),):""")
    c.source = s
notebook(cells, "q4_pose3.ipynb", gpu=False)


# =============================================================================================== q4_finetune_both
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Q4 · Step 8 — VideoMAE on both players, one orientation, the last 0.3 s

Three changes to the fine-tuned VideoMAE of step 3, each from the course or the TA:

1. **Watch both players** (lecture 7 tip): the kicker view and the goalkeeper view go through the same backbone, and the two heads (kick, keeper) see both.
2. **One orientation** (TA's tracking notebook): clips whose goalkeeper is left of the kicker are mirrored, so the goal is always on the right; their labels and foot are swapped, and the prediction is swapped back. No random mirroring.
3. **Only the end, densely** ("not every frame is equally informative"): 16 frames 0.02 s apart covering the last 0.3 s before the end of the clip, re-cut from the video at its own frame rate (step 1 used a 25 Hz grid over 0.6 s). Clips filmed at 25–30 fps repeat frames on this grid.

The crops follow the step-1 tracks (centres interpolated to each frame's time), with the same size and smoothing as step 1. Same 5 source-grouped folds; private probabilities average the 5 fold models.

Inputs: the competition data and **q4_extract** (`q4_clips.csv`, `q4_tracks.pkl`). Output: `q4_ft4_probs.npz` (model **D4** for the stack). GPU T4 ×2, about 75 min. In the editor (interactive session) it runs one short fold as a smoke test.
""")

code(r"""
import os, glob, pickle, time, warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from transformers import VideoMAEModel
warnings.filterwarnings("ignore")
cv2.setNumThreads(1)
RUN_TYPE = os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "")
SMOKE = os.environ.get("Q4_SMOKE", "1" if RUN_TYPE == "Interactive" else "0") == "1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("q4_out")
os.makedirs(OUT, exist_ok=True)


def find_one(name, roots=("/kaggle/input", "/kaggle/working", "/content", ".")):
    for root in roots:
        hits = sorted(glob.glob(os.path.join(root, "**", name), recursive=True), key=len)
        if hits:
            return hits[0]
    raise FileNotFoundError(name)


C = pd.read_csv(find_one("q4_clips.csv"))
with open(find_one("q4_tracks.pkl"), "rb") as fh:
    TR = pickle.load(fh)
N = len(C)
KICK, GK = ["left", "middle", "right"], ["left", "stands in the middle", "right"]
FLIP = np.array([2, 1, 0])
pub = C["split"].eq("public").values
P, Q = np.where(pub)[0], np.where(~pub)[0]
yk = C["kick_direction"].map({k: i for i, k in enumerate(KICK)}).fillna(-1).astype(int).values
yg = C["goalkeeper_direction"].map({k: i for i, k in enumerate(GK)}).fillna(-1).astype(int).values
foot = np.where(C["preferred_foot"].eq("right"), 1.0, -1.0).astype(np.float32)
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)       # identical to the other steps
FOLDS = [(P[a], P[b]) for a, b in sgkf.split(P, yk[P].astype(float), C["source_id"].values[P])]
PUB_DIR = os.path.dirname(find_one(C["clip"].iloc[P[0]]))
PRIV_DIR = os.path.dirname(find_one(C["clip"].iloc[Q[0]]))
PATHS = [f"{PUB_DIR if p else PRIV_DIR}/{c}" for p, c in zip(pub, C["clip"])]
TODO = list(range(N)) if not SMOKE else list(P[:96]) + list(Q[:16])
print(f"{len(TODO)} clips | {torch.cuda.device_count()} GPU(s) | mode {'SMOKE' if SMOKE else 'FULL'}")
""")

md(r"""
## 1. Kicker and goalkeeper views over the last 0.3 s
""")

code(r"""
T1, DT1 = TR["T"], TR["DT"]                          # the step-1 grid: 16 frames, 0.04 s apart
TF, DTF, S = 16, 0.02, 256                           # this step: 16 frames, 0.02 s apart, 256 x 256 crops


def read_end(path, fps_meta):
    # frames nearest to a 50 Hz grid ending at the clip's last frame, and how long before the end each grid point is
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or fps_meta
    buf = deque(maxlen=int(np.ceil(0.45 * max(fps, fps_meta, 25))) + 4)
    ts, n = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        buf.append((n, f))
        n += 1
    cap.release()
    if n == 0:
        return None, None
    ts = np.asarray(ts)
    if n < 2 or not np.all(np.diff(ts) > 0):
        ts = np.arange(n) / fps_meta
    ts = ts - ts[0]
    grid = ts[-1] - DTF * np.arange(TF)[::-1]
    idx = np.maximum(np.abs(ts[None, :] - grid[:, None]).argmin(1), buf[0][0])
    return [buf[j - buf[0][0]][1] for j in idx], ts[-1] - np.maximum(grid, 0)


def boxes_of(D, track):                              # as in step 1: (T1, 4) boxes with gaps interpolated, or None
    B = np.full((T1, 4), np.nan)
    for t, j in enumerate(track):
        if j is not None:
            B[t] = D[t]["boxes"][j]
    ok = np.isfinite(B[:, 0])
    if not ok.any():
        return None
    for k in range(4):
        B[:, k] = np.interp(np.arange(T1), np.where(ok)[0], B[ok, k])
    return B


def smooth(a, k=5):                                  # as in step 1
    p = k // 2
    ap = np.pad(a, ((p, p), (0, 0)), mode="edge")
    return np.stack([np.convolve(ap[:, j], np.ones(k) / k, mode="valid") for j in range(a.shape[1])], 1)


def crop_sq(frame, cx, cy, side):                    # as in step 1
    side = int(round(side))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    H, W = frame.shape[:2]
    canvas = np.zeros((side, side, 3), np.uint8)
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + side, W), min(y0 + side, H)
    if xb > xa and yb > ya:
        canvas[ya - y0:yb - y0, xa - x0:xb - x0] = frame[ya:yb, xa:xb]
    return cv2.resize(canvas, (S, S), interpolation=cv2.INTER_AREA if side > S else cv2.INTER_CUBIC)


def geometry(i):
    # centres on the step-1 grid, crop sizes (same rules as step 1) and the orientation: -1 = keeper left of kicker
    D, m = TR["dets"][i], TR["meta"][i]
    W, H = m["W"], m["H"]
    lim = min(W, H)
    kb, gb = boxes_of(D, TR["tracks"][i]["kicker"]), boxes_of(D, TR["tracks"][i]["keeper"])
    if kb is not None:
        kh = kb[:, 3] - kb[:, 1]
        kc = smooth(np.stack([(kb[:, 0] + kb[:, 2]) / 2, (kb[:, 1] + kb[:, 3]) / 2 + 0.1 * kh], 1))
        ks = float(np.clip(2.2 * np.median(kh), 96, lim))
    else:
        kc, ks = np.tile([W * .5, H * .5], (T1, 1)), float(lim)
    if gb is not None:
        gc = smooth(np.stack([(gb[:, 0] + gb[:, 2]) / 2, (gb[:, 1] + gb[:, 3]) / 2], 1))
        gs = float(np.clip(2.6 * np.median(gb[:, 3] - gb[:, 1]), 96, lim))
    else:
        gc, gs = np.tile([W * .5, H * .5], (T1, 1)), float(lim)
    side = -1 if kb is not None and gb is not None and (gc[-1, 0] - kc[-1, 0]) < -0.08 * W else 1
    return kc, ks, gc, gs, side


def cut(i):
    kc, ks, gc, gs, side = geometry(i)
    frames, before = read_end(PATHS[i], float(C["fps"].iloc[i]))
    if frames is None:
        blank = cv2.imencode(".jpg", np.zeros((S, S, 3), np.uint8))[1].tobytes()
        return [[blank] * TF, [blank] * TF], side
    q = np.clip((T1 - 1) - before / DT1, 0, T1 - 1)  # where each frame falls on the step-1 grid
    views = [[], []]
    for f, qi in zip(frames, q):
        for v, (c, sd) in enumerate(((kc, ks), (gc, gs))):
            im = crop_sq(f, np.interp(qi, np.arange(T1), c[:, 0]), np.interp(qi, np.arange(T1), c[:, 1]), sd)
            views[v].append(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
    return views, side


CROPS = [None] * N
SIDE = np.ones(N, int)
t0 = time.time()
with ThreadPoolExecutor(4) as ex:
    for k, (i, (views, side)) in enumerate(zip(TODO, ex.map(cut, TODO))):
        CROPS[i], SIDE[i] = views, side
        if (k + 1) % 200 == 0 or k + 1 == len(TODO):
            print(f"crops: {k + 1}/{len(TODO)} clips, {(time.time() - t0) / 60:.1f} min", flush=True)
print(f"goal right of the kicker in {np.mean(SIDE[TODO] > 0):.1%} of clips (the rest are mirrored)")
""")

md(r"""
## 2. Data, model and training
""")

code(r"""
SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
dec = lambda b: cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
ORIENT = "canonical"                                 # "mirror": random mirror images in training, mirror TTA


class Clips(Dataset):
    def __init__(self, idx, train, mirror=False):
        self.idx, self.train, self.mirror = np.asarray(idx), train, mirror

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        rng = np.random.default_rng() if self.train else None
        if ORIENT == "canonical":
            flip = SIDE[i] < 0                       # one orientation: the goal on the right
        else:
            flip = (rng.random() < 0.5) if self.train else self.mirror
        clips = []
        for v in range(2):
            frames = np.stack([dec(b) for b in CROPS[i][v]])
            T_, H, W = frames.shape[:3]
            if self.train:                           # the same random crop on every frame of the view
                s = int(H * rng.uniform(0.85, 1.0))
                y0, x0 = rng.integers(0, H - s + 1), rng.integers(0, W - s + 1)
                frames = frames[:, y0:y0 + s, x0:x0 + s]
            frames = np.stack([cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_AREA) for f in frames])
            x = frames.astype(np.float32) / 255
            if self.train:
                x = np.clip((x - 0.5) * rng.uniform(0.85, 1.15) + 0.5 + rng.uniform(-0.08, 0.08), 0, 1)
            if flip:
                x = x[:, :, ::-1]
            clips.append(((x - MEAN) / STD).transpose(0, 3, 1, 2))
        lk, lg = yk[i], yg[i]
        if flip and lk >= 0:
            lk, lg = FLIP[lk], FLIP[lg]
        f = -foot[i] if flip else foot[i]
        return torch.from_numpy(np.ascontiguousarray(np.stack(clips))), torch.tensor([f]), lk, lg


BACKBONE = "MCG-NJU/videomae-base-finetuned-ssv2"


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        try:
            self.bb = VideoMAEModel.from_pretrained(BACKBONE, attn_implementation="sdpa")
        except Exception:
            self.bb = VideoMAEModel.from_pretrained(BACKBONE)
        d = self.bb.config.hidden_size
        self.foot = nn.Linear(1, 32)
        self.head = nn.Sequential(nn.LayerNorm(2 * d + 32), nn.Dropout(0.3), nn.Linear(2 * d + 32, 6))

    def forward(self, x, f):                         # x: (B, 2 views, T, 3, S, S)
        B, V = x.shape[:2]
        h = self.bb(pixel_values=x.flatten(0, 1)).last_hidden_state.mean(1).view(B, -1)
        out = self.head(torch.cat([h, self.foot(f)], 1))
        return out[:, :3], out[:, 3:]


EPOCHS, BS, LR = (1, 8, 3e-5) if SMOKE else (6, 8, 3e-5)


def predict(model, idx):
    model.eval()
    idx = np.asarray(idx)
    pk, pg = np.zeros((len(idx), 3)), np.zeros((len(idx), 3))
    passes = (False,) if ORIENT == "canonical" else (False, True)
    with torch.no_grad():
        for mirror in passes:
            k_, g_ = [], []
            for x, f, _, _ in DataLoader(Clips(idx, False, mirror), batch_size=16, num_workers=4):
                with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                    a, b = model(x.to(DEVICE), f.to(DEVICE))
                k_.append(a.float().softmax(1).cpu().numpy())
                g_.append(b.float().softmax(1).cpu().numpy())
            k_, g_ = np.concatenate(k_), np.concatenate(g_)
            back = SIDE[idx] < 0 if ORIENT == "canonical" else np.full(len(idx), mirror)
            k_[back], g_[back] = k_[back][:, FLIP], g_[back][:, FLIP]        # back to the clip's own orientation
            pk += k_ / len(passes)
            pg += g_ / len(passes)
    return pk, pg


def train_fold(tr, seed):
    torch.manual_seed(seed)
    net = Net().to(DEVICE)
    model = nn.DataParallel(net) if torch.cuda.device_count() > 1 else net
    params = [{"params": net.bb.parameters(), "lr": LR}, {"params": list(net.foot.parameters()) + list(net.head.parameters()), "lr": LR * 30}]
    opt = torch.optim.AdamW(params, weight_decay=0.05)
    dl = DataLoader(Clips(tr, True), batch_size=BS, shuffle=True, num_workers=4, drop_last=True)
    steps = EPOCHS * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[LR, LR * 30], total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        tot = 0.0
        for x, f, lk, lg in dl:
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                a, b = model(x.to(DEVICE), f.to(DEVICE))
                loss = 0.7 * F.cross_entropy(a.float(), lk.to(DEVICE), label_smoothing=0.1) \
                    + 0.3 * F.cross_entropy(b.float(), lg.to(DEVICE), label_smoothing=0.1)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        print(f"  epoch {ep + 1}/{EPOCHS}: loss {tot / len(dl):.4f}, {(time.time() - t0) / 60:.1f} min", flush=True)
    return model
""")

md(r"""
## 3. Five source-grouped folds
""")

code(r"""
PK, PG = np.zeros((N, 3)), np.zeros((N, 3))
use = set(TODO)
folds = FOLDS[:1] if SMOKE else FOLDS
qq = np.array([i for i in Q if i in use])
for f, (tr, va) in enumerate(folds):
    tr, va = np.array([i for i in tr if i in use]), np.array([i for i in va if i in use])
    print(f"fold {f + 1}/{len(folds)}: {len(tr)} train clips, {len(va)} validation clips", flush=True)
    model = train_fold(tr, seed=300 + f)
    PK[va], PG[va] = predict(model, va)
    ak, ag = (PK[va].argmax(1) == yk[va]).mean(), (PG[va].argmax(1) == yg[va]).mean()
    print(f"fold {f + 1}: kick {ak:.3f}, keeper {ag:.3f}, score {0.7 * ak + 0.3 * ag:.4f}", flush=True)
    qk, qg = predict(model, qq)
    PK[qq] += qk / len(folds)
    PG[qq] += qg / len(folds)
    del model
    torch.cuda.empty_cache()

done = np.concatenate([np.array([i for i in va if i in use]) for _, va in folds])
ak, ag = (PK[done].argmax(1) == yk[done]).mean(), (PG[done].argmax(1) == yg[done]).mean()
print(f"out-of-fold: kick {ak:.4f}, keeper {ag:.4f}, score {0.7 * ak + 0.3 * ag:.4f} on {len(done)} clips")
np.savez_compressed(f"{OUT}/q4_ft4_probs.npz", clip=C["clip"].values, kick=PK, keeper=PG)
pd.DataFrame({"clip": C["clip"].values[Q], "kick_direction": np.array(KICK)[PK[Q].argmax(1)],
              "goalkeeper_direction": np.array(GK)[PG[Q].argmax(1)], "goal_outcome": "goal"}) \
    .to_csv(f"{OUT}/submission_D4.csv", index=False)
""")

notebook(cells, "q4_finetune_both.ipynb", gpu=True)

# D5: the same model with another set of seeds. D6: random mirror images + mirror TTA instead of one orientation.
base = copy.deepcopy(cells)
for path, reps in (("q4_finetune_both5.ipynb", (("seed=300 + f", "seed=500 + f"), ("q4_ft4_probs.npz", "q4_ft5_probs.npz"),
                                                ("submission_D4.csv", "submission_D5.csv"), ("model **D4**", "model **D5**"),
                                                ("# Q4 · Step 8 —", "# Q4 · Step 8b (model D5: D4 with another set of seeds) —"))),
                   ("q4_finetune_both6.ipynb", (("seed=300 + f", "seed=600 + f"), ("q4_ft4_probs.npz", "q4_ft6_probs.npz"),
                                                ("submission_D4.csv", "submission_D6.csv"), ("model **D4**", "model **D6**"),
                                                ('ORIENT = "canonical"', 'ORIENT = "mirror"'),
                                                ("# Q4 · Step 8 —", "# Q4 · Step 8c (model D6: D4 with mirror augmentation instead of one orientation) —")))):
    cells = copy.deepcopy(base)
    for c in cells:
        for old, new in reps:
            c.source = c.source.replace(old, new)
    notebook(cells, path, gpu=True)

# =============================================================================================== q4_last5
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Q4 · Step 10 — G: the last five frames, whole-body pose and CatBoost

The kick is decided in the last moments before contact, so this step looks only at the **last five video frames** of every clip (at the clip's own frame rate: 0.08–0.2 s), once the kicker and the goalkeeper have been located and tracked over the last 2 s (steps 1 and 6):

1. **Whole-body pose.** RTMW (COCO-WholeBody through `rtmlib`) on the kicker and the goalkeeper in each of the five frames: the 17 body joints plus the big toe, small toe and heel of each foot.
2. **Background alignment** (lecture 7 + the TA's notebook). Lucas–Kanade on background corners and RANSAC homographies (players and letterbox masked) map every frame into the last frame, so camera pan and zoom do not look like player motion. The same is done over the last 2 s on the 20 Hz grid of step 6, for the run-up and the goalkeeper's drift.
3. **One kicking foot.** Every left-footed kicker is mirrored (x negated, left/right joints swapped, labels swapped back afterwards), so every kicker kicks with his right foot and "kicking foot" / "plant foot" mean the same thing in every clip.
4. **Kick branch (CatBoost).** Skeleton and joint motion over the five frames, the shape of both feet (heel → big toe and big toe → small toe vectors), hips, shoulders and torso relative to the kicker → goalkeeper axis (the direction of the goal), the run-up direction and speed.
5. **Goalkeeper branch (CatBoost).** The goalkeeper's pose in the last **three** frames, his camera-corrected displacement and speed, lean (hips over ankles), knee bend and arms, and his drift over the last 0.6 s.
6. **Fallback.** Where a player's pose is unreliable (no box, mean keypoint score below 0.3) that branch's prediction comes from a basic CatBoost that only sees boxes and camera-corrected positions.

Validation: the same 5 folds grouped by source video as every other step. A second variant, **Gm**, uses mirror augmentation (both orientations of every training clip, mirror test-time augmentation) instead of the one-foot representation.

Inputs: the competition data, **q4_extract** (`q4_clips.csv`) and **q4_pose** (`q4_pose_kp.npz`). Outputs: `q4_g_probs.npz`, `q4_gm_probs.npz` (models **G**, **Gm** for the stack) and `q4_last5_pose.npz` (whole-body keypoints, boxes and homographies, reused by step 11). GPU (RTMW through onnxruntime-gpu, CPU fallback), about 45 min. In the editor it runs on 48 clips as a smoke test.
""")

code(r"""
import os, sys, glob, time, subprocess, warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, cv2, torch
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
warnings.filterwarnings("ignore")
cv2.setNumThreads(1)                                 # clips run in parallel threads instead
RUN_TYPE = os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "")
SMOKE = os.environ.get("Q4_SMOKE", "1" if RUN_TYPE == "Interactive" else "0") == "1"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("q4_out")
os.makedirs(OUT, exist_ok=True)


def find_one(name, roots=("/kaggle/input", "/kaggle/working", "/content", ".")):
    for root in roots:
        hits = sorted(glob.glob(os.path.join(root, "**", name), recursive=True), key=len)
        if hits:
            return hits[0]
    raise FileNotFoundError(name)


C = pd.read_csv(find_one("q4_clips.csv"))
N = len(C)
KICK, GK = ["left", "middle", "right"], ["left", "stands in the middle", "right"]
FLIP = np.array([2, 1, 0])
FLIP_KP = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15])
FLIP23 = np.r_[FLIP_KP, 17 + np.array([3, 4, 5, 0, 1, 2])]          # body joints + feet (big toe, small toe, heel)
pub = C["split"].eq("public").values
P, Q = np.where(pub)[0], np.where(~pub)[0]
yk = C["kick_direction"].map({k: i for i, k in enumerate(KICK)}).fillna(-1).astype(int).values
yg = C["goalkeeper_direction"].map({k: i for i, k in enumerate(GK)}).fillna(-1).astype(int).values
foot = np.where(C["preferred_foot"].eq("right"), 1.0, -1.0).astype(np.float32)
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)       # identical to the other steps
FOLDS = [(P[a], P[b]) for a, b in sgkf.split(P, yk[P].astype(float), C["source_id"].values[P])]

z = np.load(find_one("q4_pose_kp.npz"), allow_pickle=True)
order = pd.Series(np.arange(len(z["clip"])), index=z["clip"]).reindex(C["clip"]).values
BX = z["boxes"][order]                               # (N, 2, 40, 4) kicker / goalkeeper boxes of step 6, 20 Hz grid
T2, DT2 = BX.shape[2], 0.05
PUB_DIR = os.path.dirname(find_one(C["clip"].iloc[P[0]]))
PRIV_DIR = os.path.dirname(find_one(C["clip"].iloc[Q[0]]))
PATHS = [f"{PUB_DIR if p else PRIV_DIR}/{c}" for p, c in zip(pub, C["clip"])]
TODO = list(range(N)) if not SMOKE else list(P[:40]) + list(Q[:8])
print(f"{len(TODO)} clips | mode {'SMOKE' if SMOKE else 'FULL'} | boxes {BX.shape}")
""")

code(r"""
def pip(*args):
    return subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args]).returncode == 0


pip("--no-deps", "rtmlib")
GPU = torch.cuda.is_available()
if GPU:                                              # RTMW on the T4 through onnxruntime-gpu, else on the CPU
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "onnxruntime", "onnxruntime-gpu"])
    GPU = pip("onnxruntime-gpu")
if not GPU:
    pip("onnxruntime")
import onnxruntime as ort
if GPU and hasattr(ort, "preload_dlls"):
    try:
        ort.preload_dlls()                           # the CUDA / cuDNN libraries PyTorch already ships
    except Exception as e:
        print("preload_dlls:", repr(e))
DEV = "cuda" if GPU and "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"
from rtmlib import Wholebody
POSE = Wholebody(mode="balanced", backend="onnxruntime", device=DEV).pose_model     # RTMW-x, 256 x 192
sess = getattr(POSE, "session", None)
print("onnxruntime", ort.__version__, "| RTMW runs on", sess.get_providers() if sess is not None else DEV)
""")

md(r"""
## 1. The last five frames: boxes, background alignment, whole-body pose
""")

code(r"""
NL, NG = 5, 3                                        # the last five frames (kicker), the last three (goalkeeper)
S = 0.5                                              # homographies are fitted at half resolution
SM, SI = np.diag([S, S, 1.0]), np.diag([1 / S, 1 / S, 1.0])


def read_clip(path, fps_meta):
    # the 20 Hz grid of step 6 over the last 2 s, the last NL video frames and how long before the end each one is
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or fps_meta
    buf = deque(maxlen=int(np.ceil(2.1 * max(fps, fps_meta, 25))) + 4)
    ts, n = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        buf.append((n, f))
        n += 1
    cap.release()
    if n == 0:
        return None
    ts = np.asarray(ts)
    if n < 2 or not np.all(np.diff(ts) > 0):
        ts = np.arange(n) / fps_meta
    ts = ts - ts[0]
    grid = ts[-1] - DT2 * np.arange(T2)[::-1]
    idx = np.maximum(np.abs(ts[None, :] - grid[:, None]).argmin(1), buf[0][0])
    last = np.array([max(n - NL + k, buf[0][0]) for k in range(NL)])   # a short clip repeats its first frame
    return [buf[j - buf[0][0]][1] for j in idx], [buf[j - buf[0][0]][1] for j in last], ts[-1] - ts[last]


def sane(Hm, w, h):                                  # a step between nearby frames cannot move the view far
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    return np.abs(cv2.perspectiveTransform(c, Hm).reshape(-1, 2) - c.reshape(-1, 2)).max() < 0.25 * w


def chain(frames, boxes):
    # (T, 3, 3) homographies mapping frame t into the last frame, (T,) RANSAC inliers of each step (0 = identity used)
    T = len(frames)
    cache, gray = {}, []                             # repeated frames share one grayscale array
    for f in frames:
        if id(f) not in cache:
            cache[id(f)] = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None, fx=S, fy=S, interpolation=cv2.INTER_AREA)
        gray.append(cache[id(f)])
    h, w = gray[0].shape
    base = np.zeros((h, w), np.uint8)
    base[np.ix_(gray[-1].mean(1) > 12, gray[-1].mean(0) > 12)] = 255       # letterbox bars stay out
    H_ref, inl, steps = np.tile(np.eye(3), (T, 1, 1)), np.zeros(T, np.int32), []
    for t in range(T - 1):
        Hs = np.eye(3)
        if gray[t] is not gray[t + 1]:
            mask = base.copy()
            for b in list(boxes[:, t]) + list(boxes[:, t + 1]):           # both players stay out
                if np.isfinite(b[0]):
                    m = 0.3 * (b[3] - b[1])
                    x0, y0, x1, y1 = (int(max(v * S, 0)) for v in (b[0] - m, b[1] - m, b[2] + m, b[3] + m))
                    mask[y0:y1, x0:x1] = 0
            p0 = cv2.goodFeaturesToTrack(gray[t], maxCorners=600, qualityLevel=0.01, minDistance=7, mask=mask)
            if p0 is not None and len(p0) >= 12:
                p1, ok, _ = cv2.calcOpticalFlowPyrLK(gray[t], gray[t + 1], p0, None, winSize=(21, 21), maxLevel=3)
                ok = ok.ravel() == 1
                if ok.sum() >= 12:
                    Hm, inm = cv2.findHomography(p0[ok], p1[ok], cv2.RANSAC, 1.5)
                    if Hm is not None and inm.sum() >= 12 and sane(Hm, w, h):
                        Hs, inl[t] = Hm, int(inm.sum())
        steps.append(SI @ Hs @ SM)                   # the same step at full resolution
    for t in range(T - 2, -1, -1):
        H_ref[t] = H_ref[t + 1] @ steps[t]
    return H_ref, inl


def boxes_at(i, before):
    # (2, len(before), 4): kicker / goalkeeper boxes at these times before the end, interpolated on the step-6 grid
    q = (T2 - 1) - np.asarray(before) / DT2
    out = np.full((2, len(q), 4), np.nan)
    for p in range(2):
        B = BX[i, p].astype(np.float64)
        ok = np.isfinite(B[:, 0])
        if ok.any():
            for k in range(4):
                out[p, :, k] = np.interp(q, np.where(ok)[0], B[ok, k])
    return out


def wholebody(frames, B):
    # (2, NL, 23, 3): body joints + feet (x, y, score) in frame pixels; zeros where a player has no box
    out = np.zeros((2, len(frames), 23, 3), np.float32)
    for t, f in enumerate(frames):
        bb = [(p, B[p, t]) for p in range(2) if np.isfinite(B[p, t, 0])]
        if bb:
            kp, sc = POSE(f, bboxes=[[float(v) for v in b] for _, b in bb])
            for (p, _), k, s in zip(bb, kp, sc):
                out[p, t, :, :2], out[p, t, :, 2] = k[:23], s[:23]
    return out


FAILED = []


def prep(i):                                         # video, boxes and homographies of one clip (in a thread)
    try:
        r = read_clip(PATHS[i], float(C["fps"].iloc[i]))
        if r is None:
            return i, None
        grid, last, before = r
        href, inl = chain(grid, BX[i])
        b5 = boxes_at(i, before)
        h5, inl5 = chain(last, b5)
        return i, (last, before, b5, href, inl, h5, inl5)
    except Exception as e:
        FAILED.append((C["clip"].iloc[i], repr(e)))
        return i, None


def prefetch(fn, items, depth=8, workers=4):
    with ThreadPoolExecutor(workers) as ex:
        it, q = iter(items), deque()
        for x in it:
            q.append(ex.submit(fn, x))
            if len(q) >= depth:
                break
        while q:
            yield q.popleft().result()
            nxt = next(it, None)
            if nxt is not None:
                q.append(ex.submit(fn, nxt))


KP5 = np.zeros((N, 2, NL, 23, 3), np.float32)
B5 = np.full((N, 2, NL, 4), np.nan, np.float32)
H5 = np.tile(np.eye(3), (N, NL, 1, 1)).astype(np.float32)
INL5 = np.zeros((N, NL), np.int32)
HREF = np.tile(np.eye(3), (N, T2, 1, 1)).astype(np.float32)
INL = np.zeros((N, T2), np.int32)
BEFORE = np.tile(np.arange(NL)[::-1] / 25.0, (N, 1)).astype(np.float32)
t0 = time.time()
for k, (i, r) in enumerate(prefetch(prep, TODO)):
    if r is not None:
        try:
            last, before, b5, href, inl, h5, inl5 = r
            KP5[i] = wholebody(last, b5)
            B5[i], H5[i], INL5[i], HREF[i], INL[i], BEFORE[i] = b5, h5, inl5, href, inl, before
        except Exception as e:
            FAILED.append((C["clip"].iloc[i], repr(e)))
    if (k + 1) % 200 == 0 or k + 1 == len(TODO):
        print(f"last five frames: {k + 1}/{len(TODO)} clips, {(time.time() - t0) / 60:.1f} min", flush=True)
np.savez_compressed(f"{OUT}/q4_last5_pose.npz", clip=C["clip"].values, kp5=KP5, b5=B5, h5=H5, inl5=INL5,
                    href=HREF, inl=INL, before=BEFORE)
done = np.array(TODO)
print(f"failures: {len(FAILED)} {FAILED[:3]}")
print(f"mean RTMW score, kicker {KP5[done, 0, ..., 2].mean():.2f} (feet {KP5[done, 0, :, 17:, 2].mean():.2f}), "
      f"goalkeeper {KP5[done, 1, ..., 2].mean():.2f} | steps aligned: last five frames "
      f"{np.mean(INL5[done, :-1] > 0):.1%}, 2 s grid {np.mean(INL[done, :-1] > 0):.1%} | "
      f"seconds covered by the five frames: median {np.median(BEFORE[done, 0]):.3f}")
""")

code(r"""
BONES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
         (15, 19), (19, 17), (17, 18), (16, 22), (22, 20), (20, 21)]
show = [i for i in TODO if pub[i]][:4]
fig, axes = plt.subplots(1, len(show), figsize=(4 * len(show), 4), squeeze=False)
for ax, i in zip(axes[0], show):
    r = read_clip(PATHS[i], float(C["fps"].iloc[i]))
    img = r[1][-1].copy()
    for p, col in ((0, (255, 0, 255)), (1, (255, 170, 0))):              # BGR: kicker magenta, goalkeeper blue
        kp = KP5[i, p, -1]
        for a, b in BONES:
            if kp[a, 2] > 0.3 and kp[b, 2] > 0.3:
                cv2.line(img, tuple(kp[a, :2].astype(int)), tuple(kp[b, :2].astype(int)), col, 1, cv2.LINE_AA)
    b = B5[i, 0, -1]
    if np.isfinite(b[0]):
        s = int(1.2 * (b[3] - b[1]))
        cx, cy = int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)
        img = img[max(cy - s, 0):cy + s, max(cx - s, 0):cx + s]
    ax.imshow(img[..., ::-1])
    ax.set_title(f"{C['clip'].iloc[i]}: kick {C['kick_direction'].iloc[i]}, {C['preferred_foot'].iloc[i]} foot", fontsize=8)
    ax.axis("off")
plt.tight_layout()
plt.savefig(f"{OUT}/q4_last5_pose.png", dpi=90)
plt.show()
""")

md(r"""
## 2. Features

All positions are in the coordinates of the last frame (camera motion removed) and in units of the player's height. The direction of the goal is the kicker → goalkeeper axis on the ground; body and foot angles are measured relative to it. `feats(i, mirror=True)` describes the mirror image of the clip (x negated, left and right swapped), so a left-footed kicker becomes a right-footed one.
""")

code(r"""
J23 = ["nose", "leye", "reye", "lear", "rear", "lsho", "rsho", "lelb", "relb", "lwri", "rwri", "lhip", "rhip",
       "lkne", "rkne", "lank", "rank", "lbtoe", "lstoe", "lheel", "rbtoe", "rstoe", "rheel"]
LEFT, RIGHT = (17, 18, 19, 15, 13, 11), (20, 21, 22, 16, 14, 12)    # big toe, small toe, heel, ankle, knee, hip


def warp(pts, Hm):                                   # (..., 2) pixel points through a homography
    p = np.concatenate([pts, np.ones(pts.shape[:-1] + (1,))], -1) @ Hm.T
    return p[..., :2] / p[..., 2:3]


wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
angle = lambda v: np.arctan2(v[..., 1], v[..., 0])


def bend(a, b, c):                                   # angle at joint b, pi = straight
    u, v = a - b, c - b
    return np.arccos(np.clip((u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9), -1, 1))


def feats(i, mirror=False):
    f, sgn = {}, (-1.0 if mirror else 1.0)
    ef = foot[i] * sgn                               # +1: kicks with the right foot in this representation
    W, H = float(C["W"].iloc[i]), float(C["H"].iloc[i])
    kp, b5 = KP5[i].astype(np.float64), B5[i].astype(np.float64)
    sc = kp[..., 2]
    pts = np.stack([np.stack([warp(kp[p, t, :, :2], H5[i, t]) for t in range(NL)]) for p in range(2)])  # (2, NL, 23, 2)
    pts[sc <= 0] = np.nan
    B = BX[i].astype(np.float64)
    hg = B[..., 3] - B[..., 1]
    sk = b5[0, -1, 3] - b5[0, -1, 1] if np.isfinite(b5[0, -1, 0]) else (np.nanmedian(hg[0]) if np.isfinite(hg[0]).any() else 100.0)
    sg = b5[1, -1, 3] - b5[1, -1, 1] if np.isfinite(b5[1, -1, 0]) else sk
    sk, sg = max(sk, 8.0), max(sg, 8.0)
    span = max(float(BEFORE[i, 0] - BEFORE[i, -1]), 1e-3)            # seconds covered by the five frames
    span1 = max(float(BEFORE[i, -2] - BEFORE[i, -1]), 1e-3)
    span3 = max(float(BEFORE[i, NL - NG] - BEFORE[i, -1]), 1e-3)
    gp = np.stack([warp(np.stack([(B[:, t, 0] + B[:, t, 2]) / 2, B[:, t, 3]], -1), HREF[i, t]) for t in range(T2)], 1)

    def origin(p):                                   # mid-hip in the last frame, else the box centre
        if sc[p, -1, [11, 12]].min() > 0.2:
            return pts[p, -1, [11, 12]].mean(0)
        b = b5[p, -1]
        return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])

    Jk, Jg = (pts[0] - origin(0)) / sk, (pts[1] - origin(1)) / sg     # (NL, 23, 2)
    sck, scg = sc[0], sc[1]
    d = (gp[1, -1] - gp[0, -1]) / sk                 # kicker -> goalkeeper on the ground: the direction of the goal
    gpk, gpg = (gp[0] - gp[0, -1]) / sk, (gp[1] - gp[1, -1]) / sk     # paths relative to the last frame
    gb = b5[1, NL - NG:]
    gfe = np.stack([warp(np.array([(b[0] + b[2]) / 2, b[3]]), H5[i, NL - NG + t]) for t, b in enumerate(gb)])
    v3 = (gfe[-1] - gfe[0]) / sg / span3
    kx = ((b5[0, -1, 0] + b5[0, -1, 2]) / 2 / W - 0.5)
    if mirror:
        Jk, Jg = Jk[:, FLIP23] * [-1, 1], Jg[:, FLIP23] * [-1, 1]
        sck, scg = sck[:, FLIP23], scg[:, FLIP23]
        d, gpk, gpg, v3, kx = d * [-1, 1], gpk * [-1, 1], gpg * [-1, 1], v3 * [-1, 1], -kx
    a0 = np.arctan2(d[1], d[0])

    # kicker: the whole skeleton in the last frame and its motion over the five frames
    for j, nm in enumerate(J23):
        f[f"k_{nm}_x"], f[f"k_{nm}_y"] = Jk[-1, j]
        f[f"k_{nm}_s"] = sck[-1, j]
        f[f"k_{nm}_vx"], f[f"k_{nm}_vy"] = (Jk[-1, j] - Jk[0, j]) / span
        f[f"k_{nm}_v1x"], f[f"k_{nm}_v1y"] = (Jk[-1, j] - Jk[-2, j]) / span1
    # the kicking foot and the plant foot
    kick_side, plant_side = (RIGHT, LEFT) if ef > 0 else (LEFT, RIGHT)
    for tag, (bt, st, he, an, kn, hp) in (("kf", kick_side), ("pf", plant_side)):
        for t, tt in ((-1, ""), (0, "0")):
            v = Jk[t, bt] - Jk[t, he]                # heel -> big toe: where the foot points
            w = Jk[t, st] - Jk[t, bt]                # big toe -> small toe: across the foot
            f[f"{tag}{tt}_toe_dx"], f[f"{tag}{tt}_toe_dy"] = v
            f[f"{tag}{tt}_toe_len"], f[f"{tag}{tt}_toe_ang"] = np.hypot(*v), wrap(angle(v) - a0)
            f[f"{tag}{tt}_wid_dx"], f[f"{tag}{tt}_wid_dy"] = w
            f[f"{tag}{tt}_wid_ang"] = wrap(angle(w) - a0)
            f[f"{tag}{tt}_shin_ang"] = wrap(angle(Jk[t, kn] - Jk[t, an]) - a0)
            f[f"{tag}{tt}_knee"] = bend(Jk[t, hp], Jk[t, kn], Jk[t, an])
        f[f"{tag}_score"] = sck[:, [bt, st, he, an]].mean()
        f[f"{tag}_speed"] = np.nanmean(np.linalg.norm(Jk[-1, [bt, he, an]] - Jk[0, [bt, he, an]], axis=-1)) / span
        f[f"{tag}_x"], f[f"{tag}_y"] = Jk[-1, [bt, he]].mean(0)
    f["kf_rel_pf_dx"], f["kf_rel_pf_dy"] = Jk[-1, kick_side[0]] - Jk[-1, plant_side[0]]
    for nm, (a, b) in (("hips", (11, 12)), ("shoulders", (5, 6)), ("ankles", (15, 16)), ("knees", (13, 14))):
        for t, tt in ((-1, ""), (0, "0")):
            v = Jk[t, b] - Jk[t, a]                  # left -> right
            f[f"k_{nm}{tt}_dx"], f[f"k_{nm}{tt}_dy"] = v
            f[f"k_{nm}{tt}_ang"] = wrap(angle(v) - a0)
    f["k_hip_twist"] = wrap(f["k_hips_ang"] - f["k_hips0_ang"])
    f["k_shoulder_twist"] = wrap(f["k_shoulders_ang"] - f["k_shoulders0_ang"])
    tor = Jk[-1, [5, 6]].mean(0) - Jk[-1, [11, 12]].mean(0)          # hips -> shoulders: lean
    f["k_torso_dx"], f["k_torso_dy"], f["k_torso_ang"] = tor[0], tor[1], wrap(angle(tor) - a0)
    f["k_score"] = sck.mean()

    # goalkeeper: pose in the last three frames, displacement and speed
    G3 = Jg[NL - NG:]
    for j, nm in enumerate(J23):
        f[f"g_{nm}_x"], f[f"g_{nm}_y"] = G3[-1, j]
        f[f"g_{nm}_vx"], f[f"g_{nm}_vy"] = (G3[-1, j] - G3[0, j]) / span3
    hip, ank = G3[:, [11, 12]].mean(1), G3[:, [15, 16]].mean(1)
    f["g_lean"] = hip[-1, 0] - ank[-1, 0]             # hips over ankles: weight shift
    f["g_lean_v"] = ((hip[-1, 0] - ank[-1, 0]) - (hip[0, 0] - ank[0, 0])) / span3
    f["g_shoulder_ang"], f["g_hip_ang"] = angle(G3[-1, 6] - G3[-1, 5]), angle(G3[-1, 12] - G3[-1, 11])
    f["g_arm_span"] = np.hypot(*(G3[-1, 10] - G3[-1, 9]))
    f["g_wrist_h"] = np.nanmean(G3[-1, [9, 10], 1] - G3[-1, [5, 6], 1])
    f["g_lknee"], f["g_rknee"] = bend(G3[-1, 11], G3[-1, 13], G3[-1, 15]), bend(G3[-1, 12], G3[-1, 14], G3[-1, 16])
    f["g_score"] = scg[NL - NG:].mean()
    f["gb_vx"], f["gb_vy"] = v3                       # camera-corrected ground speed over the last three frames
    asp = lambda b: (b[2] - b[0]) / max(b[3] - b[1], 1.0)
    f["gb_aspect"], f["gb_aspect_v"] = asp(gb[-1]), (asp(gb[-1]) - asp(gb[0])) / span3
    for t, nm in ((27, "0.6"), (33, "0.3"), (36, "0.15")):
        f[f"gb_drift{nm}_dx"], f[f"gb_drift{nm}_dy"] = -gpg[t]        # drift up to the end, camera removed

    # geometry relative to the goal and the run-up (boxes only)
    f["geo_dx"], f["geo_dy"], f["geo_dist"], f["geo_ang"] = d[0], d[1], np.hypot(*d), a0
    f["geo_size_ratio"], f["geo_kx"], f["geo_ky"], f["geo_kh"] = sg / sk, kx, b5[0, -1, 3] / H, sk / H
    for t, nm in ((0, "2.0"), (10, "1.5"), (20, "1.0"), (28, "0.55"), (33, "0.3"), (36, "0.15")):
        f[f"geo_run{nm}_dx"], f[f"geo_run{nm}_dy"] = gpk[t]
    for a, nm in ((20, "1.0"), (28, "0.55"), (33, "0.3")):
        v = -gpk[a]
        f[f"geo_runup{nm}_speed"] = np.hypot(*v) / (DT2 * (T2 - 1 - a))
        f[f"geo_runup{nm}_ang"] = wrap(angle(v) - a0)
    f["foot"], f["side"] = ef, (np.sign(d[0]) if np.isfinite(d[0]) else 0.0)
    return f


FX = pd.DataFrame([feats(i) for i in range(N)]).astype(np.float32).replace([np.inf, -np.inf], np.nan)
FM = pd.DataFrame([feats(i, True) for i in range(N)]).astype(np.float32).replace([np.inf, -np.inf], np.nan)
UNI = foot < 0                                       # one kicking foot: every left-footed kicker is mirrored
FU = pd.DataFrame(np.where(UNI[:, None], FM.values, FX.values), columns=FX.columns)
YKU = np.where(UNI, FLIP[np.clip(yk, 0, 2)], yk)
YGU = np.where(UNI, FLIP[np.clip(yg, 0, 2)], yg)
QK = np.isfinite(B5[:, 0, -1, 0]) & (KP5[:, 0, :, :, 2].mean((1, 2)) >= 0.3)
QG = np.isfinite(B5[:, 1, -1, 0]) & (KP5[:, 1, NL - NG:, :, 2].mean((1, 2)) >= 0.3)
cols = list(FX.columns)
KCOLS = [c for c in cols if c.startswith(("k_", "kf", "pf", "geo_"))] + ["foot", "side"]
KBASIC = [c for c in cols if c.startswith("geo_")] + ["foot", "side"]
GCOLS = [c for c in cols if c.startswith(("g_", "gb_", "geo_"))] + ["foot", "side"]
GBASIC = [c for c in cols if c.startswith(("gb_", "geo_"))] + ["foot", "side"]
print(f"features: kick {len(KCOLS)} (basic {len(KBASIC)}), goalkeeper {len(GCOLS)} (basic {len(GBASIC)}) | "
      f"reliable pose: kicker {QK[done].mean():.1%}, goalkeeper {QG[done].mean():.1%}")
""")

md(r"""
## 3. CatBoost: kick branch, goalkeeper branch, fallback to the basic model
""")

code(r"""
from catboost import CatBoostClassifier
CB = dict(iterations=800, learning_rate=0.03, depth=6, l2_leaf_reg=5, loss_function="MultiClass", verbose=0,
          thread_count=4, allow_writing_files=False)


def fit_models(X, y, use_cols, seeds=(0, 1, 2)):
    return [CatBoostClassifier(random_seed=s, **CB).fit(X[use_cols], y.astype(int)) for s in seeds]


def proba(models, X, use_cols):
    p = np.zeros((len(X), 3))
    for m in models:
        q = np.zeros((len(X), 3))
        q[:, np.asarray(m.classes_).astype(int)] = m.predict_proba(X[use_cols])
        p += q / len(models)
    return p


def fold(tr, te, mode):
    # mode "one_foot": left-footed kickers mirrored; "mirror": both orientations of every training clip + mirror TTA
    if mode == "one_foot":
        Xtr, ytk, ytg = FU.iloc[tr], YKU[tr], YGU[tr]
        tests = [(FU.iloc[te], UNI[te])]
    else:
        Xtr = pd.concat([FX.iloc[tr], FM.iloc[tr]])
        ytk, ytg = np.r_[yk[tr], FLIP[yk[tr]]], np.r_[yg[tr], FLIP[yg[tr]]]
        tests = [(FX.iloc[te], np.zeros(len(te), bool)), (FM.iloc[te], np.ones(len(te), bool))]
    res = []
    for use_cols, basic, y, ok in ((KCOLS, KBASIC, ytk, QK[te]), (GCOLS, GBASIC, ytg, QG[te])):
        full, base = fit_models(Xtr, y, use_cols), fit_models(Xtr, y, basic)
        p = np.zeros((len(te), 3))
        for Xte, back in tests:
            q = np.where(ok[:, None], proba(full, Xte, use_cols), proba(base, Xte, basic))   # unreliable pose -> basic
            q[back] = q[back][:, FLIP]               # back to the clip's own orientation
            p += q / len(tests)
        res.append(p)
    return res


use = set(TODO)
trp, tq = np.array([i for i in P if i in use]), np.array([i for i in Q if i in use])
for name, mode, fn in (("G", "one_foot", "q4_g_probs.npz"), ("Gm", "mirror", "q4_gm_probs.npz")):
    PK, PG = np.zeros((N, 3)), np.zeros((N, 3))
    t0 = time.time()
    for f, (tr, va) in enumerate(FOLDS):
        tr, va = np.array([i for i in tr if i in use]), np.array([i for i in va if i in use])
        if len(va) == 0 or len(tr) < 8:
            continue
        PK[va], PG[va] = fold(tr, va, mode)
        ak, ag = (PK[va].argmax(1) == yk[va]).mean(), (PG[va].argmax(1) == yg[va]).mean()
        print(f"{name} fold {f + 1}: kick {ak:.3f}, keeper {ag:.3f}, score {0.7 * ak + 0.3 * ag:.4f}", flush=True)
    PK[tq], PG[tq] = fold(trp, tq, mode)
    ak, ag = (PK[trp].argmax(1) == yk[trp]).mean(), (PG[trp].argmax(1) == yg[trp]).mean()
    rk = QK[trp]
    print(f"{name} out-of-fold: kick {ak:.4f} (reliable pose {np.mean(PK[trp][rk].argmax(1) == yk[trp][rk]):.3f}, "
          f"fallback {np.mean(PK[trp][~rk].argmax(1) == yk[trp][~rk]) if (~rk).any() else float('nan'):.3f}), "
          f"keeper {ag:.4f}, score {0.7 * ak + 0.3 * ag:.4f} on {len(trp)} clips ({(time.time() - t0) / 60:.1f} min)", flush=True)
    np.savez_compressed(f"{OUT}/{fn}", clip=C["clip"].values, kick=PK, keeper=PG,
                        quality=(QK & QG).astype(np.float32))
    if mode == "one_foot":
        pd.DataFrame({"clip": C["clip"].values[Q], "kick_direction": np.array(KICK)[PK[Q].argmax(1)],
                      "goalkeeper_direction": np.array(GK)[PG[Q].argmax(1)], "goal_outcome": "goal"}) \
            .to_csv(f"{OUT}/submission_G.csv", index=False)

m = CatBoostClassifier(random_seed=0, **CB).fit(FU.iloc[trp][KCOLS], YKU[trp])          # what the kick branch uses
imp = pd.Series(m.get_feature_importance(), index=KCOLS).sort_values(ascending=False)
print("kick branch, top features:", ", ".join(f"{k} {v:.1f}" for k, v in imp.head(20).items()))
""")

notebook(cells, "q4_last5.ipynb", gpu=True)

# G2: step 10 with the last eight frames (keeper four), RTMW at 384 x 288 and plain boosting with more trees
base = copy.deepcopy(cells)
cells = copy.deepcopy(base)
G2_REPS = (("NL, NG = 5, 3", "NL, NG = 8, 4"),
           ('Wholebody(mode="balanced"', 'Wholebody(mode="performance"'),
           ("RTMW-x, 256 x 192", "RTMW-x, 384 x 288"),
           ('CB = dict(iterations=800, learning_rate=0.03, depth=6, l2_leaf_reg=5, loss_function="MultiClass", verbose=0,',
            'CB = dict(iterations=1500, learning_rate=0.03, depth=6, l2_leaf_reg=5, loss_function="MultiClass", verbose=0, boosting_type="Plain",'),
           ("q4_g_probs.npz", "q4_g2_probs.npz"), ("q4_gm_probs.npz", "q4_g2m_probs.npz"),
           ("q4_last5_pose.npz", "q4_last8_pose.npz"), ("submission_G.csv", "submission_G2.csv"),
           ('("G", "one_foot"', '("G2", "one_foot"'), ('("Gm", "mirror"', '("G2m", "mirror"'),
           ("# Q4 · Step 10 — G: the last five frames, whole-body pose and CatBoost",
            "# Q4 · Step 10b — G2: step 10 with the last eight frames (goalkeeper four), RTMW at 384 x 288, plain boosting"))
for old, new in G2_REPS:
    hits = sum(c.source.count(old) for c in cells)
    assert hits >= 1, old
    for c in cells:
        c.source = c.source.replace(old, new)
notebook(cells, "q4_last8.ipynb", gpu=True)

# =============================================================================================== q4_last8_3d
# G3: step 10b's kick branch with the kicker's 3D body from SAM 3D Body (step 11c) turned into geometry, CPU only.
g2 = copy.deepcopy(cells)
pick = lambda key: next(c for c in g2 if key in c.source)
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Q4 · Step 10c — G3: the last frames in 3D (SAM 3D Body geometry) + CatBoost

Step 10b (G2) describes the kicker with 2D whole-body keypoints. Step 11c ran SAM 3D Body on the kicker in the last five frames and kept its 70 3D keypoints (camera coordinates, centred and scaled). This notebook turns them into geometry that a 2D skeleton cannot give — the **yaw of the hips and shoulders** relative to the goal, the **twist** between them, the lean of the torso and the head, the three segments of the **kicking leg** and of the **plant leg** as 3D directions, the plant foot's position relative to the pelvis and to the kicking foot, both arms — in the last three frames, with their change over the five frames, and adds them to G2's kick features. CatBoost is retrained for the kick only (the goalkeeper branch is G2's, copied). Same representation as G2: one kicking foot (**G3**) or mirror augmentation (**G3m**), with the box-only fallback where the 2D pose is unreliable; missing 3D frames are missing values.

Inputs: the competition data, **q4_extract** (`q4_clips.csv`), **q4_pose** (`q4_pose_kp.npz`), **q4_last8** (`q4_last8_pose.npz`, `q4_g2_probs.npz`, `q4_g2m_probs.npz`) and **q4_last5_j3d** (`q4_j3d_feats.npz`). Outputs: `q4_g3_probs.npz`, `q4_g3m_probs.npz`. CPU, about an hour.
""")
cells.append(copy.deepcopy(pick("C = pd.read_csv")))

md(r"""
## 1. Saved keypoints of the last eight frames (2D) and of the last five (3D)
""")
code(r"""
NL, NG = 8, 4                                        # step 10b: the last eight frames (kicker), the last four (goalkeeper)
z = np.load(find_one("q4_last8_pose.npz"), allow_pickle=True)
o = pd.Series(np.arange(len(z["clip"])), index=z["clip"]).reindex(C["clip"]).values
KP5, B5, H5, INL5, HREF, INL, BEFORE = (z[k][o] for k in ("kp5", "b5", "h5", "inl5", "href", "inl", "before"))
assert KP5.shape[2] == NL, KP5.shape
z3 = np.load(find_one("q4_j3d_feats.npz"), allow_pickle=True)
o3 = pd.Series(np.arange(len(z3["clip"])), index=z3["clip"]).reindex(C["clip"]).values
X3, M3, DTOK = z3["x"][o3].astype(np.float32), z3["mask"][o3], int(z3["ntok"])
NL3 = X3.shape[1]                                    # the last five native frames = the last five of the eight above
K3 = X3[:, :, DTOK:DTOK + 210].reshape(N, NL3, 70, 3).copy()
K3[~M3] = np.nan
done, FAILED = np.arange(N), []
print(f"2D keypoints {KP5.shape}, 3D keypoints {K3.shape}, kicker in 3D in {M3.mean():.1%} of the frames "
      f"({np.isfinite(K3[:, -1, 0, 0]).mean():.1%} of the last frames)")
""")
cells.append(copy.deepcopy(next(c for c in g2 if c.source.startswith("## 2."))))
cells.append(copy.deepcopy(pick("def feats(")))

md(r"""
## 2b. Geometry of the 3D body
""")
code(r"""
MHR = ["nose", "left-eye", "right-eye", "left-ear", "right-ear", "left-shoulder", "right-shoulder", "left-elbow", "right-elbow",
       "left-hip", "right-hip", "left-knee", "right-knee", "left-ankle", "right-ankle", "left-big-toe-tip", "left-small-toe-tip",
       "left-heel", "right-big-toe-tip", "right-small-toe-tip", "right-heel"] + \
      [f"right-{f}-{p}" for f in ("thumb", "index", "middle", "ring", "pinky") for p in ("tip", "first-joint", "second-joint", "third-joint")] + \
      ["right-wrist"] + \
      [f"left-{f}-{p}" for f in ("thumb", "index", "middle", "ring", "pinky") for p in ("tip", "first-joint", "second-joint", "third-joint")] + \
      ["left-wrist", "left-olecranon", "right-olecranon", "left-cubital-fossa", "right-cubital-fossa", "left-acromion", "right-acromion", "neck"]
assert len(MHR) == 70
J = {n: i for i, n in enumerate(MHR)}
FLIP70 = np.array([J[n.replace("left-", "@").replace("right-", "left-").replace("@", "right-")] for n in MHR])
LEG = {"right": tuple(J[f"right-{n}"] for n in ("hip", "knee", "ankle", "big-toe-tip", "heel", "shoulder", "elbow", "wrist")),
       "left": tuple(J[f"left-{n}"] for n in ("hip", "knee", "ankle", "big-toe-tip", "heel", "shoulder", "elbow", "wrist"))}
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
yaw = lambda v: np.arctan2(v[..., 2], v[..., 0])     # direction in the ground plane; 0 = straight towards the goal (+x)
SIDE = FX["side"].values                             # +1: the goalkeeper is to the right of the kicker in the clip
VEL = ["hips_yaw", "sho_yaw", "twist", "torso_x", "torso_z", "head_x", "head_z", "kthigh_x", "kthigh_z", "kshin_x", "kshin_z",
       "kfoot_yaw", "kknee", "khipflex", "pfoot_yaw", "pknee", "karm_y", "parm_y", "pelvis_y", "pelvis_z", "kank_x", "kank_z", "pk_dx", "pk_dz"]
ANG = {"hips_yaw", "sho_yaw", "twist", "kfoot_yaw", "pfoot_yaw"}


def one(K, ef):
    # K: (70, 3) in camera coordinates (x right, y down, z depth), the goal at +x; ef > 0: kicks with the right foot
    g = {}
    mh, ms = (K[J["left-hip"]] + K[J["right-hip"]]) / 2, (K[J["left-shoulder"]] + K[J["right-shoulder"]]) / 2
    hips, shos = unit(K[J["right-hip"]] - K[J["left-hip"]]), unit(K[J["right-shoulder"]] - K[J["left-shoulder"]])
    tor, head = unit(ms - mh), unit(K[J["nose"]] - K[J["neck"]])
    g["hips_x"], g["hips_z"], g["hips_yaw"] = hips[0], hips[2], yaw(hips)
    g["sho_x"], g["sho_z"], g["sho_yaw"] = shos[0], shos[2], yaw(shos)
    g["twist"] = wrap(yaw(shos) - yaw(hips))
    g["torso_x"], g["torso_y"], g["torso_z"] = tor
    g["head_x"], g["head_y"], g["head_z"] = head
    kick, plant = (LEG["right"], LEG["left"]) if ef > 0 else (LEG["left"], LEG["right"])
    for tag, (hp, kn, an, bt, he, sh, el, wr) in (("k", kick), ("p", plant)):
        thigh, shin, ft, arm = unit(K[kn] - K[hp]), unit(K[an] - K[kn]), unit(K[bt] - K[he]), unit(K[wr] - K[sh])
        g[f"{tag}thigh_x"], g[f"{tag}thigh_y"], g[f"{tag}thigh_z"] = thigh
        g[f"{tag}shin_x"], g[f"{tag}shin_y"], g[f"{tag}shin_z"] = shin
        g[f"{tag}foot_x"], g[f"{tag}foot_y"], g[f"{tag}foot_z"], g[f"{tag}foot_yaw"] = ft[0], ft[1], ft[2], yaw(ft)
        g[f"{tag}knee"] = bend(K[hp], K[kn], K[an])
        g[f"{tag}hipflex"] = np.arccos(np.clip(-(thigh * tor).sum(), -1, 1))     # thigh against the torso
        g[f"{tag}arm_x"], g[f"{tag}arm_y"], g[f"{tag}arm_z"] = arm
        g[f"{tag}elbow"] = bend(K[sh], K[el], K[wr])
        g[f"{tag}ank_x"], g[f"{tag}ank_y"], g[f"{tag}ank_z"] = K[an] - mh      # ankle relative to the pelvis
    g["pk_dx"], g["pk_dy"], g["pk_dz"] = K[plant[2]] - K[kick[2]]             # plant ankle relative to the kicking ankle
    g["pelvis_y"], g["pelvis_z"] = mh[1], mh[2]
    return g


def feats3d(i, mirror=False):
    sgn = -1.0 if mirror else 1.0
    ef = foot[i] * sgn
    K = K3[i].copy()                                 # step 11c mirrored every left-footed kicker
    if UNI[i]:
        K = K[:, FLIP70] * [-1, 1, 1]                # the clip's own orientation
    if mirror:
        K = K[:, FLIP70] * [-1, 1, 1]
    K = K * [SIDE[i] * sgn, 1, 1]                    # the goal at +x
    per = [one(K[t], ef) for t in range(NL3)]
    f = {}
    for k in range(3):                               # the last three frames: t0 = the last one
        for key, v in per[-1 - k].items():
            f[f"d3_{key}_t{k}"] = v
    bef = BEFORE[i, NL - NL3:]
    span, span1 = max(float(bef[0] - bef[-1]), 1e-3), max(float(bef[-2] - bef[-1]), 1e-3)
    for key in VEL:                                  # change over the five frames and over the last step
        a, b, c = per[-1][key], per[0][key], per[-2][key]
        if key in ANG:
            f[f"d3_{key}_v"], f[f"d3_{key}_v1"] = wrap(a - b) / span, wrap(a - c) / span1
        else:
            f[f"d3_{key}_v"], f[f"d3_{key}_v1"] = (a - b) / span, (a - c) / span1
    return f


t0 = time.time()
F3X = pd.DataFrame([feats3d(i) for i in range(N)]).astype(np.float32).replace([np.inf, -np.inf], np.nan)
F3M = pd.DataFrame([feats3d(i, True) for i in range(N)]).astype(np.float32).replace([np.inf, -np.inf], np.nan)
F3U = pd.DataFrame(np.where(UNI[:, None], F3M.values, F3X.values), columns=F3X.columns)
FX, FM, FU = pd.concat([FX, F3X], axis=1), pd.concat([FM, F3M], axis=1), pd.concat([FU, F3U], axis=1)
D3COLS = list(F3X.columns)
KCOLS = KCOLS + D3COLS
print(f"{len(D3COLS)} 3D features in {time.time() - t0:.0f} s -> kick features {len(KCOLS)}; "
      f"3D missing in the last frame for {F3X['d3_hips_yaw_t0'].isna().mean():.1%} of the clips")
""")

md(r"""
## 3. CatBoost: the kick branch with 3D geometry (goalkeeper branch copied from G2)
""")
code(r"""
from catboost import CatBoostClassifier
CB = dict(iterations=1500, learning_rate=0.03, depth=6, l2_leaf_reg=5, rsm=0.5, loss_function="MultiClass", verbose=0,
          thread_count=4, allow_writing_files=False, boosting_type="Plain")


def fit_models(X, y, use_cols, seeds=(0, 1, 2)):
    return [CatBoostClassifier(random_seed=s, **CB).fit(X[use_cols], y.astype(int)) for s in seeds]


def proba(models, X, use_cols):
    p = np.zeros((len(X), 3))
    for m in models:
        q = np.zeros((len(X), 3))
        q[:, np.asarray(m.classes_).astype(int)] = m.predict_proba(X[use_cols])
        p += q / len(models)
    return p


def fold_kick(tr, te, mode):
    # mode "one_foot": left-footed kickers mirrored; "mirror": both orientations of every training clip + mirror TTA
    if mode == "one_foot":
        Xtr, ytk = FU.iloc[tr], YKU[tr]
        tests = [(FU.iloc[te], UNI[te])]
    else:
        Xtr, ytk = pd.concat([FX.iloc[tr], FM.iloc[tr]]), np.r_[yk[tr], FLIP[yk[tr]]]
        tests = [(FX.iloc[te], np.zeros(len(te), bool)), (FM.iloc[te], np.ones(len(te), bool))]
    full, base = fit_models(Xtr, ytk, KCOLS), fit_models(Xtr, ytk, KBASIC)
    p = np.zeros((len(te), 3))
    for Xte, back in tests:
        q = np.where(QK[te][:, None], proba(full, Xte, KCOLS), proba(base, Xte, KBASIC))   # unreliable pose -> basic
        q[back] = q[back][:, FLIP]                   # back to the clip's own orientation
        p += q / len(tests)
    return p


use = set(TODO)
trp, tq = np.array([i for i in P if i in use]), np.array([i for i in Q if i in use])
for name, mode, fn, g2fn in (("G3", "one_foot", "q4_g3_probs.npz", "q4_g2_probs.npz"),
                             ("G3m", "mirror", "q4_g3m_probs.npz", "q4_g2m_probs.npz")):
    zg = np.load(find_one(g2fn), allow_pickle=True)
    og = pd.Series(np.arange(len(zg["clip"])), index=zg["clip"]).reindex(C["clip"]).values
    PG, PK2 = zg["keeper"][og], zg["kick"][og]       # G2's goalkeeper branch is reused; its kick branch is the baseline
    PK = np.zeros((N, 3))
    t0 = time.time()
    for f, (tr, va) in enumerate(FOLDS):
        tr, va = np.array([i for i in tr if i in use]), np.array([i for i in va if i in use])
        if len(va) == 0 or len(tr) < 8:
            continue
        PK[va] = fold_kick(tr, va, mode)
        ak, a2 = (PK[va].argmax(1) == yk[va]).mean(), (PK2[va].argmax(1) == yk[va]).mean()
        print(f"{name} fold {f + 1}: kick {ak:.3f} (G2 {a2:.3f}), {(time.time() - t0) / 60:.1f} min", flush=True)
    PK[tq] = fold_kick(trp, tq, mode)
    ak, a2, ag = (PK[trp].argmax(1) == yk[trp]).mean(), (PK2[trp].argmax(1) == yk[trp]).mean(), (PG[trp].argmax(1) == yg[trp]).mean()
    print(f"{name} out-of-fold: kick {ak:.4f} (G2 {a2:.4f}), keeper {ag:.4f} (G2's), score {0.7 * ak + 0.3 * ag:.4f} "
          f"on {len(trp)} clips ({(time.time() - t0) / 60:.1f} min)", flush=True)
    np.savez_compressed(f"{OUT}/{fn}", clip=C["clip"].values, kick=PK, keeper=PG, quality=zg["quality"][og])
    if mode == "one_foot":
        pd.DataFrame({"clip": C["clip"].values[Q], "kick_direction": np.array(KICK)[PK[Q].argmax(1)],
                      "goalkeeper_direction": np.array(GK)[PG[Q].argmax(1)], "goal_outcome": "goal"}) \
            .to_csv(f"{OUT}/submission_G3.csv", index=False)

m = CatBoostClassifier(random_seed=0, **CB).fit(FU.iloc[trp][KCOLS], YKU[trp])
imp = pd.Series(m.get_feature_importance(), index=KCOLS).sort_values(ascending=False)
print("kick branch, top features:", ", ".join(f"{k} {v:.1f}" for k, v in imp.head(25).items()))
print(f"3D features among the top 40: {sum(k.startswith('d3_') for k in imp.head(40).index)}; "
      f"share of the importance: {imp[[k for k in imp.index if k.startswith('d3_')]].sum() / imp.sum():.1%}")
""")
notebook(cells, "q4_last8_3d.ipynb", gpu=False)

# =============================================================================================== q4_last8_3dg
# G4: G3 on step 11f's fixed-time grid (the kicker's geometry 40 ms apart, the last frame averaged with its mirror-image
# estimate) plus a goalkeeper branch with the goalkeeper's 3D body. CPU only; G4 (one kicking foot) and G4m (mirror
# augmentation) are separate notebooks so that they can run side by side.
g3 = copy.deepcopy(cells)
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Q4 · Step 10d — G4: 3D geometry on a fixed-time grid, for the kicker and the goalkeeper + CatBoost

Step 10c (G3) added the kicker's 3D geometry from SAM 3D Body to G2's features, but over the last five *native* frames: 0.08 s at 60 fps, 0.20 s at 25 fps. Step 11f put both players on a **40 ms grid** (the kicker back to −0.20 s, the goalkeeper back to −0.12 s), so here

* the **kick branch** is G3's with the geometry at −0, −40 and −80 ms and velocities over the same 0.2 s in every clip; the last frame's body is the mean of SAM 3D Body's direct estimate and its estimate from the mirror image (mirrored back);
* the **goalkeeper branch** is new: G2's 2D goalkeeper features plus the goalkeeper's 3D body — the lean of the pelvis and the shoulders over the ankles (in depth too, which a side-on camera hides in 2D), hip and shoulder yaw, the stance (ankle and knee spread), both legs and arms — at the last three grid points, with their change over 0.12 s.

Same representation as G2/G3: one kicking foot (**G4**) or mirror augmentation (**G4m**), the box-only fallback where the 2D pose is unreliable; missing 3D frames are missing values. Inputs: the competition data, **q4_extract** (`q4_clips.csv`), **q4_pose** (`q4_pose_kp.npz`), **q4_last8** (`q4_last8_pose.npz`, `q4_g2_probs.npz`, `q4_g2m_probs.npz`), **q4_j3d_grid** (`q4_j3d_grid.npz`) and, for the comparison only, **q4_last8_3d** (`q4_g3_probs.npz`). Outputs: `q4_g4_probs.npz` (or `q4_g4m_probs.npz`). CPU, about two hours.
""")
cells.append(copy.deepcopy(pick("C = pd.read_csv")))

md(r"""
## 1. Saved keypoints: the last eight frames (2D) and the 40 ms grid (3D)
""")
code(r"""
NL, NG = 8, 4                                        # step 10b: the last eight frames (kicker), the last four (goalkeeper)
z = np.load(find_one("q4_last8_pose.npz"), allow_pickle=True)
o = pd.Series(np.arange(len(z["clip"])), index=z["clip"]).reindex(C["clip"]).values
KP5, B5, H5, INL5, HREF, INL, BEFORE = (z[k][o] for k in ("kp5", "b5", "h5", "inl5", "href", "inl", "before"))
assert KP5.shape[2] == NL, KP5.shape
zg = np.load(find_one("q4_j3d_grid.npz"), allow_pickle=True)
og = pd.Series(np.arange(len(zg["clip"])), index=zg["clip"]).reindex(C["clip"]).values
DTOK, GDT = int(zg["ntok"]), float(zg["dt"])
XK, MK, XM0, MM0, XG, MG = (zg[k][og] for k in ("xk", "mk", "xm0", "mm0", "xg", "mg"))
KFLIP, FPS = zg["kflip"][og], zg["fps"][og]
NK3, NG3 = XK.shape[1], XG.shape[1]                  # grid points, index 0 = the last frame
kp3 = lambda x: x[..., DTOK:DTOK + 210].astype(np.float32).reshape(x.shape[:-1] + (70, 3)).copy()
K3, KM0, G3K = kp3(XK), kp3(XM0), kp3(XG)
K3[~MK], KM0[~MM0], G3K[~MG] = np.nan, np.nan, np.nan
done, FAILED = np.arange(N), []
print(f"2D keypoints {KP5.shape}; 3D kicker {K3.shape} at {MK.mean():.1%} of the grid points, mirrored last frame "
      f"{MM0.mean():.1%}, goalkeeper {G3K.shape} at {MG.mean():.1%}; grid step {GDT} s")
""")
cells.append(copy.deepcopy(next(c for c in g2 if c.source.startswith("## 2."))))
cells.append(copy.deepcopy(pick("def feats(")))

md(r"""
## 2b. The kicker's 3D body on the grid
""")
code(next(c.source for c in g3 if "def feats3d(" in c.source).split("def feats3d(")[0].rstrip() + "\n\n\n" + r"""
def kicker_frames(i):
    # (NK3, 70, 3) oldest -> newest in step 11c's one-foot orientation; the last frame = mean of the direct estimate and
    # the mirror-image one (mirrored back) when both exist
    K = K3[i, ::-1].copy()
    Km = KM0[i][FLIP70] * [-1, 1, 1]
    if np.isfinite(Km[0, 0]):
        K[-1] = (K[-1] + Km) / 2 if np.isfinite(K[-1, 0, 0]) else Km
    return K


def feats3d(i, mirror=False):
    sgn = -1.0 if mirror else 1.0
    ef = foot[i] * sgn
    K = kicker_frames(i)
    if UNI[i]:
        K = K[:, FLIP70] * [-1, 1, 1]                # the clip's own orientation
    if mirror:
        K = K[:, FLIP70] * [-1, 1, 1]
    K = K * [SIDE[i] * sgn, 1, 1]                    # the goal at +x
    per = [one(K[t], ef) for t in range(NK3)]
    f = {}
    for k in range(3):                               # t0 = the last frame, t1 = -40 ms, t2 = -80 ms
        for key, v in per[-1 - k].items():
            f[f"d3_{key}_t{k}"] = v
    span, span1 = GDT * (NK3 - 1), GDT               # 0.20 s and 0.04 s in every clip
    for key in VEL:
        a, b, c = per[-1][key], per[0][key], per[-2][key]
        if key in ANG:
            f[f"d3_{key}_v"], f[f"d3_{key}_v1"] = wrap(a - b) / span, wrap(a - c) / span1
        else:
            f[f"d3_{key}_v"], f[f"d3_{key}_v1"] = (a - b) / span, (a - c) / span1
    f["d3_fps"] = FPS[i]
    return f


t0 = time.time()
F3X = pd.DataFrame([feats3d(i) for i in range(N)]).astype(np.float32).replace([np.inf, -np.inf], np.nan)
F3M = pd.DataFrame([feats3d(i, True) for i in range(N)]).astype(np.float32).replace([np.inf, -np.inf], np.nan)
F3U = pd.DataFrame(np.where(UNI[:, None], F3M.values, F3X.values), columns=F3X.columns)
D3COLS = list(F3X.columns)
print(f"{len(D3COLS)} kicker 3D features in {time.time() - t0:.0f} s; "
      f"3D missing in the last frame for {F3X['d3_hips_yaw_t0'].isna().mean():.1%} of the clips")
""")

md(r"""
## 2c. The goalkeeper's 3D body on the grid
""")
code(r"""
GVEL = ["tor_x", "tor_z", "tor_yaw", "hips_yaw", "sho_yaw", "twist", "head_x", "head_z", "lean_x", "lean_z", "com_x", "com_z",
        "lknee", "rknee", "spread_x", "spread_z", "kspread_x", "larm_x", "rarm_x", "larm_y", "rarm_y", "pelvis_y",
        "lthigh_x", "rthigh_x", "lshin_x", "rshin_x", "lank_y", "rank_y"]
GANG = {"tor_yaw", "hips_yaw", "sho_yaw", "twist"}


def oneg(K):
    # the goalkeeper: K (70, 3) in camera coordinates (x right, y down, z depth), the kicker at -x
    g = {}
    mh, ms = (K[J["left-hip"]] + K[J["right-hip"]]) / 2, (K[J["left-shoulder"]] + K[J["right-shoulder"]]) / 2
    ma = (K[J["left-ankle"]] + K[J["right-ankle"]]) / 2
    hips, shos = unit(K[J["right-hip"]] - K[J["left-hip"]]), unit(K[J["right-shoulder"]] - K[J["left-shoulder"]])
    tor, head = unit(ms - mh), unit(K[J["nose"]] - K[J["neck"]])
    g["tor_x"], g["tor_y"], g["tor_z"], g["tor_yaw"] = tor[0], tor[1], tor[2], yaw(tor)
    g["hips_x"], g["hips_z"], g["hips_yaw"] = hips[0], hips[2], yaw(hips)
    g["sho_x"], g["sho_z"], g["sho_yaw"] = shos[0], shos[2], yaw(shos)
    g["twist"] = wrap(yaw(shos) - yaw(hips))
    g["head_x"], g["head_y"], g["head_z"] = head
    g["lean_x"], g["lean_y"], g["lean_z"] = mh - ma           # pelvis over the ankles: the weight shift, in depth too
    g["com_x"], g["com_y"], g["com_z"] = ms - ma              # shoulders over the ankles
    g["spread_x"], g["spread_y"], g["spread_z"] = K[J["right-ankle"]] - K[J["left-ankle"]]
    g["kspread_x"], g["kspread_z"] = (K[J["right-knee"]] - K[J["left-knee"]])[[0, 2]]
    g["pelvis_y"], g["pelvis_z"] = mh[1], mh[2]
    for tag, side in (("l", "left"), ("r", "right")):
        hp, kn, an, sh, el, wr = (J[f"{side}-{n}"] for n in ("hip", "knee", "ankle", "shoulder", "elbow", "wrist"))
        thigh, shin, arm = unit(K[kn] - K[hp]), unit(K[an] - K[kn]), K[wr] - K[sh]
        g[f"{tag}thigh_x"], g[f"{tag}thigh_y"], g[f"{tag}thigh_z"] = thigh
        g[f"{tag}shin_x"], g[f"{tag}shin_y"], g[f"{tag}shin_z"] = shin
        g[f"{tag}knee"] = bend(K[hp], K[kn], K[an])
        g[f"{tag}arm_x"], g[f"{tag}arm_y"], g[f"{tag}arm_z"] = arm
        g[f"{tag}elbow"] = bend(K[sh], K[el], K[wr])
        g[f"{tag}ank_y"] = K[an][1] - ma[1]                   # one foot already off the ground
    g["arm_asym"] = g["larm_y"] - g["rarm_y"]
    return g


def featsg(i, mirror=False):
    sgn = -1.0 if mirror else 1.0
    K = G3K[i, ::-1].copy()                          # oldest -> newest, in step 11f's canonical orientation
    if KFLIP[i]:
        K = K[:, FLIP70] * [-1, 1, 1]                # the clip's own orientation
    if mirror:
        K = K[:, FLIP70] * [-1, 1, 1]
    K = K * [SIDE[i] * sgn, 1, 1]                    # the kicker at -x
    per = [oneg(K[t]) for t in range(NG3)]
    f = {}
    for k in range(3):                               # t0 = the last frame, t1 = -40 ms, t2 = -80 ms
        for key, v in per[-1 - k].items():
            f[f"g3_{key}_t{k}"] = v
    span, span1 = GDT * (NG3 - 1), GDT
    for key in GVEL:
        a, b, c = per[-1][key], per[0][key], per[-2][key]
        if key in GANG:
            f[f"g3_{key}_v"], f[f"g3_{key}_v1"] = wrap(a - b) / span, wrap(a - c) / span1
        else:
            f[f"g3_{key}_v"], f[f"g3_{key}_v1"] = (a - b) / span, (a - c) / span1
    return f


t0 = time.time()
G3X = pd.DataFrame([featsg(i) for i in range(N)]).astype(np.float32).replace([np.inf, -np.inf], np.nan)
G3M = pd.DataFrame([featsg(i, True) for i in range(N)]).astype(np.float32).replace([np.inf, -np.inf], np.nan)
G3U = pd.DataFrame(np.where(UNI[:, None], G3M.values, G3X.values), columns=G3X.columns)
G3COLS = list(G3X.columns)
FX, FM, FU = pd.concat([FX, F3X, G3X], axis=1), pd.concat([FM, F3M, G3M], axis=1), pd.concat([FU, F3U, G3U], axis=1)
KCOLS, GCOLS = KCOLS + D3COLS, GCOLS + G3COLS
print(f"{len(G3COLS)} goalkeeper 3D features in {time.time() - t0:.0f} s -> kick features {len(KCOLS)}, goalkeeper "
      f"features {len(GCOLS)}; goalkeeper 3D missing in the last frame for {G3X['g3_tor_x_t0'].isna().mean():.1%} of the clips")
""")

md(r"""
## 3. CatBoost: both branches with 3D geometry, fallback to the basic model
""")
code(r"""
from catboost import CatBoostClassifier
CB = dict(iterations=1500, learning_rate=0.03, depth=6, l2_leaf_reg=5, rsm=0.5, loss_function="MultiClass", verbose=0,
          thread_count=4, allow_writing_files=False, boosting_type="Plain")
RUNS = (("G4", "one_foot", "q4_g4_probs.npz"),)


def fit_models(X, y, use_cols, seeds=(0, 1, 2)):
    return [CatBoostClassifier(random_seed=s, **CB).fit(X[use_cols], y.astype(int)) for s in seeds]


def proba(models, X, use_cols):
    p = np.zeros((len(X), 3))
    for m in models:
        q = np.zeros((len(X), 3))
        q[:, np.asarray(m.classes_).astype(int)] = m.predict_proba(X[use_cols])
        p += q / len(models)
    return p


def fold(tr, te, mode):
    # mode "one_foot": left-footed kickers mirrored; "mirror": both orientations of every training clip + mirror TTA
    if mode == "one_foot":
        Xtr, ytk, ytg = FU.iloc[tr], YKU[tr], YGU[tr]
        tests = [(FU.iloc[te], UNI[te])]
    else:
        Xtr = pd.concat([FX.iloc[tr], FM.iloc[tr]])
        ytk, ytg = np.r_[yk[tr], FLIP[yk[tr]]], np.r_[yg[tr], FLIP[yg[tr]]]
        tests = [(FX.iloc[te], np.zeros(len(te), bool)), (FM.iloc[te], np.ones(len(te), bool))]
    res = []
    for use_cols, basic, y, ok in ((KCOLS, KBASIC, ytk, QK[te]), (GCOLS, GBASIC, ytg, QG[te])):
        full, base = fit_models(Xtr, y, use_cols), fit_models(Xtr, y, basic)
        p = np.zeros((len(te), 3))
        for Xte, back in tests:
            q = np.where(ok[:, None], proba(full, Xte, use_cols), proba(base, Xte, basic))   # unreliable pose -> basic
            q[back] = q[back][:, FLIP]               # back to the clip's own orientation
            p += q / len(tests)
        res.append(p)
    return res


def maybe(fn):                                       # find_one raises when a file is missing
    try:
        return find_one(fn)
    except FileNotFoundError:
        return None


def ref_probs(fn):                                   # an earlier model's probabilities, for the comparison only
    path = maybe(fn)
    if not path:
        return None, None
    zr = np.load(path, allow_pickle=True)
    orr = pd.Series(np.arange(len(zr["clip"])), index=zr["clip"]).reindex(C["clip"]).values
    return zr["kick"][orr], zr["keeper"][orr]


use = set(TODO)
trp, tq = np.array([i for i in P if i in use]), np.array([i for i in Q if i in use])
for name, mode, fn in RUNS:
    RK, _ = ref_probs("q4_g3_probs.npz" if mode == "one_foot" else "q4_g3m_probs.npz")
    _, RG = ref_probs("q4_g2_probs.npz" if mode == "one_foot" else "q4_g2m_probs.npz")
    PK, PG = np.zeros((N, 3)), np.zeros((N, 3))
    t0 = time.time()
    for f, (tr, va) in enumerate(FOLDS):
        tr, va = np.array([i for i in tr if i in use]), np.array([i for i in va if i in use])
        if len(va) == 0 or len(tr) < 8:
            continue
        PK[va], PG[va] = fold(tr, va, mode)
        ak, ag = (PK[va].argmax(1) == yk[va]).mean(), (PG[va].argmax(1) == yg[va]).mean()
        rk = f"(G3 {(RK[va].argmax(1) == yk[va]).mean():.3f})" if RK is not None else ""
        rg = f"(G2 {(RG[va].argmax(1) == yg[va]).mean():.3f})" if RG is not None else ""
        print(f"{name} fold {f + 1}: kick {ak:.3f} {rk}, keeper {ag:.3f} {rg}, score {0.7 * ak + 0.3 * ag:.4f}, "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
    PK[tq], PG[tq] = fold(trp, tq, mode)
    ak, ag = (PK[trp].argmax(1) == yk[trp]).mean(), (PG[trp].argmax(1) == yg[trp]).mean()
    print(f"{name} out-of-fold: kick {ak:.4f}, keeper {ag:.4f}, score {0.7 * ak + 0.3 * ag:.4f} on {len(trp)} clips "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    np.savez_compressed(f"{OUT}/{fn}", clip=C["clip"].values, kick=PK, keeper=PG, quality=(QK & QG).astype(np.float32))
    pd.DataFrame({"clip": C["clip"].values[Q], "kick_direction": np.array(KICK)[PK[Q].argmax(1)],
                  "goalkeeper_direction": np.array(GK)[PG[Q].argmax(1)], "goal_outcome": "goal"}) \
        .to_csv(f"{OUT}/submission_{name}.csv", index=False)

for tag, use_cols, y in (("kick", KCOLS, YKU), ("goalkeeper", GCOLS, YGU)):
    m = CatBoostClassifier(random_seed=0, **CB).fit(FU.iloc[trp][use_cols], y[trp])
    imp = pd.Series(m.get_feature_importance(), index=use_cols).sort_values(ascending=False)
    pre = "d3_" if tag == "kick" else "g3_"
    print(f"{tag} branch, top features:", ", ".join(f"{k} {v:.1f}" for k, v in imp.head(25).items()))
    print(f"  3D features among the top 40: {sum(k.startswith(pre) for k in imp.head(40).index)}; "
          f"share of the importance: {imp[[k for k in imp.index if k.startswith(pre)]].sum() / imp.sum():.1%}")
""")
notebook(cells, "q4_last8_3dg.ipynb", gpu=False)
g4 = copy.deepcopy(cells)
g4m = copy.deepcopy(cells)
for old, new in (('RUNS = (("G4", "one_foot", "q4_g4_probs.npz"),)', 'RUNS = (("G4m", "mirror", "q4_g4m_probs.npz"),)'),
                 ("# Q4 · Step 10d — G4:", "# Q4 · Step 10d (mirror augmentation) — G4m:")):
    assert sum(c.source.count(old) for c in g4m) == 1, old
    for c in g4m:
        c.source = c.source.replace(old, new)
notebook(g4m, "q4_last8_3dgm.ipynb", gpu=False)

# =============================================================================================== q4_last5_deep
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Q4 · Step 11 — H and J: appearance in the last frame (DINOv3) and pose features over the last five frames

Step 10 describes the last five frames with skeleton numbers. Two more branches look at the same players, with the same kicker / goalkeeper boxes (step 6) and the same one-kicking-foot representation (every left-footed kicker is mirrored, labels swapped back afterwards):

* **H — DINOv3, fine-tuned on the last frame.** DINOv3 ViT-B/16 (`timm/vit_base_patch16_dinov3.lvd1689m`, self-supervised on 1.7 B images) sees the kicker crop and the goalkeeper crop of the **last** frame and is fine-tuned end to end, to pick up what the skeleton drops: the angle of the foot and the ball, body shape and the goalkeeper's set position.
* **J — frozen pose features + GRU.** A frozen pose network (ViTPose-B) is run on both players in each of the last five frames; its internal features (the backbone feature map, averaged) and its 17 joints go into a small bidirectional GRU that learns how the pose changes over the five frames.
* **J3d — frozen SAM 3D Body + GRU** (only when a Hugging Face token with access to `facebook/sam-3d-body-dinov3` is attached as the Kaggle secret `HF_TOKEN`): 3D keypoints, body rotation and pose parameters of both players in each of the five frames, same GRU.

Same 5 source-grouped folds as every other step; private probabilities average the 5 fold models. Inputs: the competition data, **q4_extract** (`q4_clips.csv`) and **q4_pose** (`q4_pose_kp.npz`). Outputs: `q4_h_probs.npz`, `q4_j_probs.npz` (and `q4_j3d_probs.npz`). GPU T4 ×2, about 45 min (J3d about 1.5 h more). In the editor it runs one short fold as a smoke test.
""")

code(r"""
import os, sys, glob, time, subprocess, warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
warnings.filterwarnings("ignore")
cv2.setNumThreads(1)
RUN_TYPE = os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "")
SMOKE = os.environ.get("Q4_SMOKE", "1" if RUN_TYPE == "Interactive" else "0") == "1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("q4_out")
os.makedirs(OUT, exist_ok=True)


def pip(*args):
    return subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args]).returncode == 0


try:
    TIMM = tuple(int(x) for x in version("timm").split(".")[:3])
except Exception:
    TIMM = (0, 0, 0)
if TIMM < (1, 0, 20):                                # DINOv3 needs timm >= 1.0.20
    pip("-U", "timm>=1.0.20")
import timm


def find_one(name, roots=("/kaggle/input", "/kaggle/working", "/content", ".")):
    for root in roots:
        hits = sorted(glob.glob(os.path.join(root, "**", name), recursive=True), key=len)
        if hits:
            return hits[0]
    raise FileNotFoundError(name)


C = pd.read_csv(find_one("q4_clips.csv"))
N = len(C)
KICK, GK = ["left", "middle", "right"], ["left", "stands in the middle", "right"]
FLIP = np.array([2, 1, 0])
pub = C["split"].eq("public").values
P, Q = np.where(pub)[0], np.where(~pub)[0]
yk = C["kick_direction"].map({k: i for i, k in enumerate(KICK)}).fillna(-1).astype(int).values
yg = C["goalkeeper_direction"].map({k: i for i, k in enumerate(GK)}).fillna(-1).astype(int).values
foot = np.where(C["preferred_foot"].eq("right"), 1.0, -1.0).astype(np.float32)
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)       # identical to the other steps
FOLDS = [(P[a], P[b]) for a, b in sgkf.split(P, yk[P].astype(float), C["source_id"].values[P])]
UNI = foot < 0                                       # one kicking foot: every left-footed kicker is mirrored
YKU = np.where(UNI, FLIP[np.clip(yk, 0, 2)], yk)
YGU = np.where(UNI, FLIP[np.clip(yg, 0, 2)], yg)

z = np.load(find_one("q4_pose_kp.npz"), allow_pickle=True)
order = pd.Series(np.arange(len(z["clip"])), index=z["clip"]).reindex(C["clip"]).values
BX = z["boxes"][order]                               # (N, 2, 40, 4) kicker / goalkeeper boxes of step 6, 20 Hz grid
T2, DT2 = BX.shape[2], 0.05
PUB_DIR = os.path.dirname(find_one(C["clip"].iloc[P[0]]))
PRIV_DIR = os.path.dirname(find_one(C["clip"].iloc[Q[0]]))
PATHS = [f"{PUB_DIR if p else PRIV_DIR}/{c}" for p, c in zip(pub, C["clip"])]
TODO = list(range(N)) if not SMOKE else list(P[:96]) + list(Q[:16])
HF_TOKEN = os.environ.get("HF_TOKEN")
if not HF_TOKEN:
    try:
        from kaggle_secrets import UserSecretsClient
        HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        HF_TOKEN = None
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
print(f"{len(TODO)} clips | {torch.cuda.device_count()} GPU(s) | mode {'SMOKE' if SMOKE else 'FULL'} | timm {timm.__version__} | "
      f"Hugging Face token: {'yes' if HF_TOKEN else 'no'}")
""")

md(r"""
## 1. Crops of both players in the last five frames
""")

code(r"""
NL, SZ = 5, 256                                      # the last five frames, 256 x 256 crops (1.6 player heights)


def read_last(path, fps_meta):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or fps_meta
    buf = deque(maxlen=NL)
    while True:
        ok, f = cap.read()
        if not ok:
            break
        buf.append(f)
    cap.release()
    frames = list(buf)
    if not frames:
        return None, fps_meta
    return [frames[0]] * (NL - len(frames)) + frames, (fps if fps > 1 else fps_meta)


def boxes_at(i, before):                             # as in step 10: boxes interpolated on the step-6 grid
    q = (T2 - 1) - np.asarray(before) / DT2
    out = np.full((2, len(q), 4), np.nan)
    for p in range(2):
        B = BX[i, p].astype(np.float64)
        ok = np.isfinite(B[:, 0])
        if ok.any():
            for k in range(4):
                out[p, :, k] = np.interp(q, np.where(ok)[0], B[ok, k])
    return out


def crop_sq(frame, cx, cy, side):
    side = int(round(side))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    H, W = frame.shape[:2]
    canvas = np.zeros((side, side, 3), np.uint8)
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + side, W), min(y0 + side, H)
    if xb > xa and yb > ya:
        canvas[ya - y0:yb - y0, xa - x0:xb - x0] = frame[ya:yb, xa:xb]
    return cv2.resize(canvas, (SZ, SZ), interpolation=cv2.INTER_AREA if side > SZ else cv2.INTER_CUBIC)


def cut(i):
    # JPEG crops [player][frame] and each player's box inside his crop (x0, y0, x1, y1 in crop pixels)
    frames, fps = read_last(PATHS[i], float(C["fps"].iloc[i]))
    B = boxes_at(i, (NL - 1 - np.arange(NL)) / fps)
    views, boxes = [[], []], np.full((2, NL, 4), np.nan, np.float32)
    for p in range(2):
        for t in range(NL):
            b = B[p, t]
            im = np.zeros((SZ, SZ, 3), np.uint8)
            if frames is not None and np.isfinite(b[0]):
                side = max(1.6 * (b[3] - b[1]), 48.0)
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                im = crop_sq(frames[t], cx, cy, side)
                k = SZ / side
                boxes[p, t] = [(b[0] - cx) * k + SZ / 2, (b[1] - cy) * k + SZ / 2, (b[2] - cx) * k + SZ / 2, (b[3] - cy) * k + SZ / 2]
            views[p].append(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
    return views, boxes


CROPS, CBOX = [None] * N, np.full((N, 2, NL, 4), np.nan, np.float32)
t0 = time.time()
with ThreadPoolExecutor(4) as ex:
    for k, (i, (views, boxes)) in enumerate(zip(TODO, ex.map(cut, TODO))):
        CROPS[i], CBOX[i] = views, boxes
        if (k + 1) % 200 == 0 or k + 1 == len(TODO):
            print(f"crops: {k + 1}/{len(TODO)} clips, {(time.time() - t0) / 60:.1f} min", flush=True)
done = np.array(TODO)
print(f"kicker box in the last frame: {np.isfinite(CBOX[done, 0, -1, 0]).mean():.1%}, goalkeeper "
      f"{np.isfinite(CBOX[done, 1, -1, 0]).mean():.1%}")
""")

md(r"""
## 2. H — DINOv3 fine-tuned on the last frame (kicker and goalkeeper crops)
""")

code(r"""
BACKBONES = ["vit_base_patch16_dinov3.lvd1689m", "vit_base_patch14_dinov2.lvd142m"]   # DINOv2 only if DINOv3 fails


def create(name):
    return timm.create_model(name, pretrained=True, num_classes=0, **({} if "dinov3" in name else {"img_size": 224}))


for BB in BACKBONES:
    try:
        probe = create(BB)
        break
    except Exception as e:
        print(f"{BB} unavailable: {type(e).__name__}: {str(e)[:300]}")
IMG = probe.pretrained_cfg.get("input_size", (3, 256, 256))[-1] if "dinov3" in BB else 224
D_BB = probe.num_features
del probe
print(f"backbone {BB}, input {IMG} px, {D_BB} features")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
dec = lambda b: cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]


class LastFrame(Dataset):
    def __init__(self, idx, train):
        self.idx, self.train = np.asarray(idx), train

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        rng = np.random.default_rng() if self.train else None
        views = []
        for v in range(2):
            im = dec(CROPS[i][v][-1])
            if self.train:                           # random crop, brightness and contrast
                s = int(SZ * rng.uniform(0.8, 1.0))
                y0, x0 = rng.integers(0, SZ - s + 1), rng.integers(0, SZ - s + 1)
                im = im[y0:y0 + s, x0:x0 + s]
            im = cv2.resize(im, (IMG, IMG), interpolation=cv2.INTER_AREA if im.shape[0] > IMG else cv2.INTER_CUBIC)
            x = im.astype(np.float32) / 255
            if self.train:
                x = np.clip((x - 0.5) * rng.uniform(0.8, 1.2) + 0.5 + rng.uniform(-0.08, 0.08), 0, 1)
            if UNI[i]:
                x = x[:, ::-1]                       # one kicking foot
            views.append(((x - MEAN) / STD).transpose(2, 0, 1))
        return torch.from_numpy(np.ascontiguousarray(np.stack(views))), int(max(YKU[i], 0)), int(max(YGU[i], 0))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.bb = create(BB)
        self.head = nn.Sequential(nn.LayerNorm(2 * D_BB), nn.Dropout(0.3), nn.Linear(2 * D_BB, 6))

    def forward(self, x):                            # x: (B, 2 views, 3, IMG, IMG)
        B = x.shape[0]
        o = self.head(self.bb(x.flatten(0, 1)).view(B, -1))
        return o[:, :3], o[:, 3:]


EPOCHS, BS, LR = (1, 16, 2e-5) if SMOKE else (8, 16, 2e-5)


def predict(model, idx):
    model.eval()
    idx = np.asarray(idx)
    k_, g_ = [], []
    with torch.no_grad():
        for x, _, _ in DataLoader(LastFrame(idx, False), batch_size=32, num_workers=4):
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                a, b = model(x.to(DEVICE))
            k_.append(a.float().softmax(1).cpu().numpy())
            g_.append(b.float().softmax(1).cpu().numpy())
    pk, pg = np.concatenate(k_), np.concatenate(g_)
    back = UNI[idx]
    pk[back], pg[back] = pk[back][:, FLIP], pg[back][:, FLIP]        # back to the clip's own orientation
    return pk, pg


def train_fold(tr, seed):
    torch.manual_seed(seed)
    net = Net().to(DEVICE)
    model = nn.DataParallel(net) if torch.cuda.device_count() > 1 else net
    opt = torch.optim.AdamW([{"params": net.bb.parameters(), "lr": LR}, {"params": net.head.parameters(), "lr": LR * 50}],
                            weight_decay=0.05)
    dl = DataLoader(LastFrame(tr, True), batch_size=BS, shuffle=True, num_workers=4, drop_last=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[LR, LR * 50], total_steps=EPOCHS * len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        tot = 0.0
        for x, lk, lg in dl:
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                a, b = model(x.to(DEVICE))
                loss = 0.7 * F.cross_entropy(a.float(), lk.to(DEVICE), label_smoothing=0.1) \
                    + 0.3 * F.cross_entropy(b.float(), lg.to(DEVICE), label_smoothing=0.1)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        print(f"  epoch {ep + 1}/{EPOCHS}: loss {tot / len(dl):.4f}, {(time.time() - t0) / 60:.1f} min", flush=True)
    return model


PK, PG = np.zeros((N, 3)), np.zeros((N, 3))
use = set(TODO)
folds = FOLDS[:1] if SMOKE else FOLDS
qq = np.array([i for i in Q if i in use])
for f, (tr, va) in enumerate(folds):
    tr, va = np.array([i for i in tr if i in use]), np.array([i for i in va if i in use])
    print(f"H fold {f + 1}/{len(folds)}: {len(tr)} train clips, {len(va)} validation clips", flush=True)
    model = train_fold(tr, seed=700 + f)
    PK[va], PG[va] = predict(model, va)
    ak, ag = (PK[va].argmax(1) == yk[va]).mean(), (PG[va].argmax(1) == yg[va]).mean()
    print(f"H fold {f + 1}: kick {ak:.3f}, keeper {ag:.3f}, score {0.7 * ak + 0.3 * ag:.4f}", flush=True)
    qk, qg = predict(model, qq)
    PK[qq] += qk / len(folds)
    PG[qq] += qg / len(folds)
    del model
    torch.cuda.empty_cache()
dn = np.concatenate([np.array([i for i in va if i in use]) for _, va in folds])
ak, ag = (PK[dn].argmax(1) == yk[dn]).mean(), (PG[dn].argmax(1) == yg[dn]).mean()
print(f"H out-of-fold ({BB}): kick {ak:.4f}, keeper {ag:.4f}, score {0.7 * ak + 0.3 * ag:.4f} on {len(dn)} clips")
np.savez_compressed(f"{OUT}/q4_h_probs.npz", clip=C["clip"].values, kick=PK, keeper=PG)
""")

md(r"""
## 3. J — frozen pose features over the last five frames + GRU
""")

code(r"""
from transformers import AutoProcessor, VitPoseForPoseEstimation
VP_ID = "usyd-community/vitpose-base-simple"
PROC = AutoProcessor.from_pretrained(VP_ID)
VP = VitPoseForPoseEstimation.from_pretrained(VP_ID).to(DEVICE).eval()
FMAP = {}
VP.head.register_forward_hook(lambda m, inp, out: FMAP.__setitem__("x", inp[0]))   # backbone feature map


@torch.no_grad()
def vp_batch(imgs, boxes):
    # RGB crops + [x, y, w, h] boxes -> (n, 768 + 51): averaged backbone features, 17 joints (x, y in the box, peak)
    inputs = PROC(images=imgs, boxes=[[b] for b in boxes], return_tensors="pt").to(DEVICE)
    with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
        hm = VP(pixel_values=inputs["pixel_values"]).heatmaps.float()
    fm = FMAP["x"].float()
    tok = fm.mean((2, 3)) if fm.ndim == 4 else fm.mean(1)
    n, J, Hh, Wh = hm.shape
    mx, am = hm.flatten(2).max(-1)
    return torch.cat([tok, (am % Wh).float() / Wh, (am // Wh).float() / Hh, mx], 1).cpu().numpy()


jobs = [(i, p, t) for i in TODO for p in range(2) for t in range(NL) if np.isfinite(CBOX[i, p, t, 0])]
XJ, MJ, DJ = None, np.zeros((N, NL), bool), None
t0 = time.time()
for s in range(0, len(jobs), 64):
    part = jobs[s:s + 64]
    imgs, boxes = [], []
    for i, p, t in part:
        im, b = dec(CROPS[i][p][t]), CBOX[i, p, t].astype(np.float64)
        if UNI[i]:                                   # one kicking foot: the mirror image of left-footed kickers
            im, b = im[:, ::-1], np.array([SZ - b[2], b[1], SZ - b[0], b[3]])
        imgs.append(np.ascontiguousarray(im))
        boxes.append([b[0], b[1], b[2] - b[0], b[3] - b[1]])
    out = vp_batch(imgs, boxes)
    if XJ is None:
        DJ = out.shape[1]
        XJ = np.zeros((N, NL, 2 * DJ), np.float32)
    for (i, p, t), o in zip(part, out):
        XJ[i, t, p * DJ:(p + 1) * DJ] = o
        MJ[i, t] |= p == 0
    if (s // 64) % 50 == 0:
        print(f"pose features: {s + len(part)}/{len(jobs)} crops, {(time.time() - t0) / 60:.1f} min", flush=True)
MJ[~MJ.any(1)] = True
print(f"J features per frame: {XJ.shape[-1]} (two players x {DJ})")
""")

code(r"""
class SeqNet(nn.Module):
    def __init__(self, d_in, d=128):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Dropout(0.3), nn.Linear(d_in, d), nn.GELU(), nn.Dropout(0.2))
        self.gru = nn.GRU(d, d, num_layers=1, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * d, 1)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * d, 6))

    def forward(self, x, mask):
        h, _ = self.gru(self.inp(x))
        a = self.att(h).squeeze(-1).masked_fill(~mask, -1e4).softmax(1)
        o = self.head((h * a[..., None]).sum(1))
        return o[:, :3], o[:, 3:]


def gru_fit_predict(X, M, tr, te, seeds=(0, 1, 2), epochs=40, bs=64, lr=1e-3):
    # trains on the one-foot representation, returns probabilities in the clip's own orientation
    mu, sd = X[tr][M[tr]].mean(0), X[tr][M[tr]].std(0) + 1e-6           # training-fold statistics
    norm = lambda a: torch.from_numpy(((a - mu) / sd).astype(np.float32))
    Xt, Mt = norm(X[tr]), torch.from_numpy(M[tr])
    Yk, Yg = torch.from_numpy(YKU[tr].astype(np.int64)), torch.from_numpy(YGU[tr].astype(np.int64))
    pk, pg = np.zeros((len(te), 3)), np.zeros((len(te), 3))
    for seed in seeds:
        torch.manual_seed(seed)
        m = SeqNet(X.shape[-1]).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(Xt) / bs)), pct_start=0.1)
        m.train()
        for ep in range(epochs):
            perm = torch.randperm(len(Xt))
            for s in range(0, len(Xt), bs):
                b = perm[s:s + bs]
                x = Xt[b].to(DEVICE)
                lk, lg = m(x + 0.05 * torch.randn_like(x), Mt[b].to(DEVICE))
                loss = 0.7 * F.cross_entropy(lk, Yk[b].to(DEVICE), label_smoothing=0.1) \
                    + 0.3 * F.cross_entropy(lg, Yg[b].to(DEVICE), label_smoothing=0.1)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        m.eval()
        with torch.no_grad():
            a, b = m(norm(X[te]).to(DEVICE), torch.from_numpy(M[te]).to(DEVICE))
            pk += a.softmax(1).cpu().numpy() / len(seeds)
            pg += b.softmax(1).cpu().numpy() / len(seeds)
    back = UNI[te]
    pk[back], pg[back] = pk[back][:, FLIP], pg[back][:, FLIP]
    return pk, pg


def run_gru(name, X, M, fn):
    PK, PG = np.zeros((N, 3)), np.zeros((N, 3))
    trp, tq = np.array([i for i in P if i in use]), np.array([i for i in Q if i in use])
    for f, (tr, va) in enumerate(FOLDS):
        tr, va = np.array([i for i in tr if i in use]), np.array([i for i in va if i in use])
        if len(va) == 0 or len(tr) < 8:
            continue
        PK[va], PG[va] = gru_fit_predict(X, M, tr, va)
        ak, ag = (PK[va].argmax(1) == yk[va]).mean(), (PG[va].argmax(1) == yg[va]).mean()
        print(f"{name} fold {f + 1}: kick {ak:.3f}, keeper {ag:.3f}, score {0.7 * ak + 0.3 * ag:.4f}", flush=True)
    PK[tq], PG[tq] = gru_fit_predict(X, M, trp, tq)
    ak, ag = (PK[trp].argmax(1) == yk[trp]).mean(), (PG[trp].argmax(1) == yg[trp]).mean()
    print(f"{name} out-of-fold: kick {ak:.4f}, keeper {ag:.4f}, score {0.7 * ak + 0.3 * ag:.4f} on {len(trp)} clips", flush=True)
    np.savez_compressed(f"{OUT}/{fn}", clip=C["clip"].values, kick=PK, keeper=PG)


run_gru("J", XJ, MJ, "q4_j_probs.npz")
""")

md(r"""
## 4. J3d — frozen SAM 3D Body over the last five frames + GRU (needs the `HF_TOKEN` secret)

SAM 3D Body (Meta, 2025) recovers a full 3D body (Momentum Human Rig, feet included) from one image and a person box. Its weights are gated: accept the licence on https://huggingface.co/facebook/sam-3d-body-dinov3 and attach a read token as the Kaggle secret `HF_TOKEN`. Without it this section is skipped.
""")

code(r"""
def setup_sam3d():
    if not HF_TOKEN or DEVICE != "cuda":
        print("SAM 3D Body skipped: no HF_TOKEN secret" if not HF_TOKEN else "SAM 3D Body skipped: no GPU")
        return None
    try:
        repo = "/tmp/sam-3d-body"
        if not os.path.isdir(repo):
            subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/facebookresearch/sam-3d-body.git", repo], check=True)
        pip("pytorch-lightning", "yacs", "einops", "roma", "hydra-core", "pyrootutils", "loguru", "optree", "fvcore",
            "omegaconf", "dill", "rich", "jsonlines", "xtcocotools", "huggingface_hub")
        try:
            import detectron2
        except ImportError:
            pip("--no-build-isolation", "--no-deps", "git+https://github.com/facebookresearch/detectron2.git@a1ce2f9")
        sys.path.insert(0, repo)
        from sam_3d_body import load_sam_3d_body_hf, SAM3DBodyEstimator
        model, cfg = load_sam_3d_body_hf("facebook/sam-3d-body-dinov3", device="cuda")
        return SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)
    except Exception as e:
        print("SAM 3D Body unavailable:", repr(e)[:800])
        return None


EST = setup_sam3d()
if EST is not None:
    KIND = ["body"]

    def s3d(img, box):
        try:
            outs = EST.process_one_image(img, bboxes=np.array([box], np.float32), inference_type=KIND[0])
        except Exception:
            if KIND[0] == "full":
                raise
            KIND[0] = "full"
            outs = EST.process_one_image(img, bboxes=np.array([box], np.float32), inference_type="full")
        o = outs[0]
        k3 = np.asarray(o["pred_keypoints_3d"], np.float32).reshape(-1, 3)
        k3 = (k3 - k3.mean(0)) / (np.linalg.norm(k3 - k3.mean(0), axis=1).mean() + 1e-6)       # shape, not size
        return np.concatenate([k3.ravel()] + [np.asarray(o[k], np.float32).ravel() for k in ("global_rot", "body_pose_params")])

    X3, M3, D3, bad = None, np.zeros((N, NL), bool), None, 0
    t0 = time.time()
    for k, (i, p, t) in enumerate(jobs):
        im, b = dec(CROPS[i][p][t]), CBOX[i, p, t].astype(np.float64)
        if UNI[i]:
            im, b = im[:, ::-1], np.array([SZ - b[2], b[1], SZ - b[0], b[3]])
        try:
            v = s3d(np.ascontiguousarray(im), b)
            if X3 is None:
                D3 = len(v)
                X3 = np.zeros((N, NL, 2 * D3), np.float32)
            if len(v) == D3:
                X3[i, t, p * D3:(p + 1) * D3] = v
                M3[i, t] |= p == 0
        except Exception as e:
            bad += 1
            if bad <= 3:
                print("SAM 3D Body failed on a crop:", repr(e)[:300])
        if (k + 1) % 2000 == 0 or k + 1 == len(jobs):
            print(f"SAM 3D Body: {k + 1}/{len(jobs)} crops ({KIND[0]}), {(time.time() - t0) / 60:.1f} min, {bad} failures", flush=True)
    if X3 is not None:
        M3[~M3.any(1)] = True
        run_gru("J3d", X3, M3, "q4_j3d_probs.npz")
""")

notebook(cells, "q4_last5_deep.ipynb", gpu=True)

# H2: the DINOv3 branch alone, fine-tuned more gently (step 11's folds 1-2 collapsed) and two seeds averaged per fold
base = copy.deepcopy(cells)
skip = ("VitPoseForPoseEstimation", "class SeqNet", "def setup_sam3d", "## 3. J", "## 4. J3d")
cells = [c for c in copy.deepcopy(base) if not any(k in c.source for k in skip)]
H2_REPS = (("EPOCHS, BS, LR = (1, 16, 2e-5) if SMOKE else (8, 16, 2e-5)", "EPOCHS, BS, LR = (1, 16, 1e-5) if SMOKE else (10, 16, 1e-5)"),
           ('"lr": LR * 50}', '"lr": LR * 20}'), ("max_lr=[LR, LR * 50]", "max_lr=[LR, LR * 20]"),
           ("""    model = train_fold(tr, seed=700 + f)
    PK[va], PG[va] = predict(model, va)""", """    pv, qv = [], []
    for sd in (800 + f, 900 + f):                    # two seeds per fold, averaged
        model = train_fold(tr, seed=sd)
        pv.append(predict(model, va))
        qv.append(predict(model, qq))
        del model
        torch.cuda.empty_cache()
    PK[va], PG[va] = np.mean([p[0] for p in pv], 0), np.mean([p[1] for p in pv], 0)"""),
           ("""    qk, qg = predict(model, qq)
    PK[qq] += qk / len(folds)
    PG[qq] += qg / len(folds)
    del model
    torch.cuda.empty_cache()""", """    PK[qq] += np.mean([q[0] for q in qv], 0) / len(folds)
    PG[qq] += np.mean([q[1] for q in qv], 0) / len(folds)"""),
           ("q4_h_probs.npz", "q4_h2_probs.npz"), ('print(f"H fold', 'print(f"H2 fold'), ('print(f"H out-of-fold', 'print(f"H2 out-of-fold'),
           ("# Q4 · Step 11 — H and J: appearance in the last frame (DINOv3) and pose features over the last five frames",
            "# Q4 · Step 11b — H2: DINOv3 on the last frame, fine-tuned more gently, two seeds per fold"))
for old, new in H2_REPS:
    assert sum(c.source.count(old) for c in cells) >= 1, old
    for c in cells:
        c.source = c.source.replace(old, new)
notebook(cells, "q4_last5_dino2.ipynb", gpu=True)

# =============================================================================================== q4_last5_j3d
# Step 11c: J3d on its own, the third kick branch. The kicker only, five frames at full resolution, SAM 3D Body's internal
# pose token + its 3D body, one model copy per T4. Reuses step 11's setup, frame/box helpers and GRU.
setup_src = next(c.source for c in base if "HF_TOKEN = os.environ.get" in c.source)
frames_src = next(c.source for c in base if "def read_last" in c.source).split("def crop_sq")[0].rstrip()
gru_src = next(c.source for c in base if "class SeqNet" in c.source)
assert 'run_gru("J", XJ, MJ, "q4_j_probs.npz")' in gru_src
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Q4 · Step 11c — J3d: frozen SAM 3D Body on the kicker over the last five frames + GRU

The third branch of the kick model. **SAM 3D Body** (Meta, 2025; `facebook/sam-3d-body-dinov3`: a DINOv3 encoder and a promptable decoder) recovers the whole 3D body, feet included, from one image and a person box. It stays frozen. For the kicker in each of the last five frames (full-resolution frame, the step-6 box, left-footed kickers mirrored so that every kicker kicks with the right foot) it gives

* its **internal pose feature**: the decoder's final pose token, read with a hook just before the body head;
* 70 **3D keypoints**, centred and scaled (body shape, not size or distance);
* the **global body rotation** and the 133 **body pose parameters**.

The GRU of step 11 then learns how the pose changes over the five frames: **J3d** uses everything, **J3dp** only the explicit 3D body (no pose token).

The weights are gated: the Hugging Face account must have been granted access on the model page, and a read token must be attached to this notebook as the Kaggle secret `HF_TOKEN`; otherwise the notebook stops before loading anything. It runs one model copy on each T4, in fp16 when fp16 matches fp32 on sample frames.

Same 5 source-grouped folds as every other step; private probabilities average the 5 fold models. Inputs: the competition data, **q4_extract** (`q4_clips.csv`) and **q4_pose** (`q4_pose_kp.npz`). Outputs: `q4_j3d_probs.npz`, `q4_j3dp_probs.npz` and the features `q4_j3d_feats.npz`.
""")
cells.append(nbf.v4.new_code_cell(setup_src))
cells.append(nbf.v4.new_code_cell(frames_src))

md(r"""
## 1. Access check, then one SAM 3D Body copy per GPU
""")

code(r"""
import threading, queue
REPO = "facebook/sam-3d-body-dinov3"
NGPU = torch.cuda.device_count()
if not HF_TOKEN:
    raise RuntimeError("no HF_TOKEN secret attached (Add-ons > Secrets): the SAM 3D Body weights are gated")
if NGPU == 0:
    raise RuntimeError("SAM 3D Body needs a GPU")
from huggingface_hub import login, hf_hub_download
from huggingface_hub.utils import GatedRepoError, EntryNotFoundError
login(token=HF_TOKEN, add_to_git_credential=False)          # every later download finds the token
try:
    hf_hub_download(REPO, "model_config.yaml")
except GatedRepoError:
    raise RuntimeError(f"the token works but {REPO} is not open to it yet (access request still pending?)") from None
except EntryNotFoundError:
    pass
print("access to", REPO, "granted", flush=True)

REPO_DIR = "/tmp/sam-3d-body"
if not os.path.isdir(REPO_DIR):
    subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/facebookresearch/sam-3d-body.git", REPO_DIR], check=True)
HUB_DIR = os.path.join(torch.hub.get_dir(), "facebookresearch_dinov3_main")      # its DINOv3 encoder comes from torch.hub;
if not os.path.isdir(HUB_DIR):                                                    # a clone in the cache skips the GitHub API
    subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/facebookresearch/dinov3.git", HUB_DIR], check=True)
sys.path.insert(0, REPO_DIR)
pip("yacs", "roma", "braceexpand", "einops", "omegaconf", "pytorch-lightning", "termcolor", "ftfy", "regex", "submitit", "torchmetrics")
SAFE = {"yacs": "yacs", "roma": "roma", "braceexpand": "braceexpand", "einops": "einops", "omegaconf": "omegaconf",
        "pytorch_lightning": "pytorch-lightning", "lightning": "lightning", "torchmetrics": "torchmetrics",
        "termcolor": "termcolor", "ftfy": "ftfy", "regex": "regex", "submitit": "submitit", "iopath": "iopath",
        "fvcore": "fvcore", "yaml": "pyyaml", "PIL": "pillow", "skimage": "scikit-image", "loguru": "loguru",
        "pyrootutils": "pyrootutils", "hydra": "hydra-core"}


def with_deps(fn, tries=6):
    # installs a module the SAM 3D Body / DINOv3 code turns out to need (known names only), then tries again
    for _ in range(tries):
        try:
            return fn()
        except ModuleNotFoundError as e:
            name = (e.name or "").split(".")[0]
            if name not in SAFE:
                raise
            print("installing", SAFE[name], flush=True)
            pip(SAFE[name])
            for m in [m for m in sys.modules if m.split(".")[0] in ("sam_3d_body", "dinov3", "hubconf")]:
                del sys.modules[m]
    return fn()


def load_all():
    import sam_3d_body.sam_3d_body_estimator as S3E
    from sam_3d_body import load_sam_3d_body_hf, SAM3DBodyEstimator
    S3E.print = lambda *a, **k: None                 # the estimator prints a line for every image
    ests = []
    for g in range(NGPU):                            # one copy per T4, each driven by its own thread
        torch.cuda.set_device(g)
        model, cfg = load_sam_3d_body_hf(REPO)
        ests.append(SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg))
    torch.cuda.set_device(0)
    return ests


t0 = time.time()
ESTS = with_deps(load_all)
print(f"SAM 3D Body on {NGPU} GPU(s) in {(time.time() - t0) / 60:.1f} min | checkpoint backbone {ESTS[0].model.backbone_dtype} | "
      f"input {ESTS[0].cfg.MODEL.IMAGE_SIZE}", flush=True)


def add_hook(est):
    # the decoder's pose token as it enters the body head (the last call per image is the final decoder layer)
    store = [None]
    est.model.head_pose.register_forward_hook(lambda mod, args, out: store.__setitem__(0, args[0].detach().float().cpu().numpy()))
    return store


HOOKS = [add_hook(e) for e in ESTS]


def body(g, im, box):
    o = ESTS[g].process_one_image(im, bboxes=np.asarray(box, np.float32)[None], inference_type="body")[0]
    k3 = np.asarray(o["pred_keypoints_3d"], np.float32).reshape(-1, 3)
    k3 = k3 - k3.mean(0)
    k3 = k3 / (np.linalg.norm(k3, axis=1).mean() + 1e-6)                  # shape, not size or distance
    return (HOOKS[g][0][0].ravel(), k3.ravel(), np.asarray(o["global_rot"], np.float32).ravel(),
            np.asarray(o["body_pose_params"], np.float32).ravel())


vec = lambda parts: np.concatenate(parts).astype(np.float32)
""")

md(r"""
## 2. The kicker in the last five frames
""")

code(r"""
def frames_of(i):
    # the last five frames (RGB, full resolution) and the kicker's box in each; left-footed kickers mirrored
    try:
        frames, fps = read_last(PATHS[i], float(C["fps"].iloc[i]))
    except Exception:
        frames = None
    if frames is None:
        return i, None, None
    B = boxes_at(i, (NL - 1 - np.arange(NL)) / fps)[0]
    W = frames[0].shape[1]
    ims = []
    for t in range(NL):
        im = cv2.cvtColor(frames[t], cv2.COLOR_BGR2RGB)
        if UNI[i]:
            im = np.ascontiguousarray(im[:, ::-1])
            B[t] = [W - B[t, 2], B[t, 1], W - B[t, 0], B[t, 3]]
        ims.append(im)
    return i, ims, B


def set_dtype(g, dt):
    torch.cuda.set_device(g)
    m = ESTS[g].model
    if dt == torch.float32:
        m.backbone.float()
    else:
        m._set_fp16(m.backbone, dt)                  # the model's own conversion: norm layers stay in fp32
    m.backbone_dtype = dt


def timed(g):
    torch.cuda.set_device(g)
    body(g, *SAMPLES[0])                             # warm-up
    t = time.time()
    out = [body(g, im, b) for im, b in SAMPLES]
    return out, (time.time() - t) / len(SAMPLES)


# precision: a T4 has no bfloat16 units and fp16 is several times faster than fp32; fp16 is kept only if it matches fp32
SAMPLES = []
for i in TODO[:40]:
    _, ims, B = frames_of(i)
    if ims is not None:
        SAMPLES += [(ims[t], B[t]) for t in (0, NL - 1) if np.isfinite(B[t, 0])]
    if len(SAMPLES) >= 8:
        break
for g in range(NGPU):
    set_dtype(g, torch.float32)
ref, sec = timed(0)
DTOK, D3 = len(ref[0][0]), len(vec(ref[0]))
PREC, ok16 = torch.float32, False
if NGPU > 1:
    try:
        set_dtype(1, torch.float16)
        half, sec16 = timed(1)
        err = max(float(np.abs(a[1] - b[1]).max()) for a, b in zip(ref, half))
        finite = all(np.isfinite(vec(b)).all() for b in half)
        print(f"fp32 {sec:.2f} s per frame, fp16 {sec16:.2f} s; largest 3D keypoint difference fp16 vs fp32 {err:.3f}", flush=True)
        ok16 = finite and err < 0.05 and sec16 < sec
    except Exception as e:
        print(f"fp16 failed, staying in fp32: {repr(e)[:300]}", flush=True)
    if ok16:
        PREC, sec = torch.float16, sec16
        set_dtype(0, torch.float16)
    else:
        set_dtype(1, torch.float32)
print(f"backbone in {PREC}; {D3} features per frame ({DTOK} pose token); about {sec * NL * len(TODO) / NGPU / 60:.0f} min "
      f"for {len(TODO)} clips", flush=True)

use = set(TODO)
X3, M3 = np.zeros((N, NL, D3), np.float32), np.zeros((N, NL), bool)
DONE, FAIL = np.zeros(N, bool), [0] * NGPU


def prefetch(items, depth=3):
    # reads the next clips while the GPU works
    q = queue.Queue(depth)

    def run():
        for i in items:
            try:
                q.put(frames_of(i))
            except Exception:
                q.put((i, None, None))
        q.put(None)

    threading.Thread(target=run, daemon=True).start()
    while (x := q.get()) is not None:
        yield x


def worker(g, clips):
    torch.cuda.set_device(g)
    for k, (i, ims, B) in enumerate(prefetch(clips)):
        for t in range(NL):
            if ims is None or not np.isfinite(B[t, 0]):
                continue
            try:
                X3[i, t] = vec(body(g, ims[t], B[t]))
                M3[i, t] = True
            except Exception as e:
                FAIL[g] += 1
                if FAIL[g] <= 3:
                    print(f"GPU {g}: clip {i} frame {t} failed: {repr(e)[:300]}", flush=True)
        DONE[i] = True
        if g == 0 and (k + 1) % 50 == 0:
            print(f"SAM 3D Body: {int(DONE.sum())}/{len(TODO)} clips, {(time.time() - t0) / 60:.1f} min, "
                  f"{sum(FAIL)} failed frames", flush=True)


t0 = time.time()
threads = [threading.Thread(target=worker, args=(g, TODO[g::NGPU])) for g in range(NGPU)]
for th in threads:
    th.start()
for th in threads:
    th.join()
left = [i for i in TODO if not DONE[i]]
if left:                                             # a worker stopped early: finish its clips on GPU 0
    print(f"{len(left)} clips left over, finishing them on GPU 0", flush=True)
    worker(0, left)
done = np.array(TODO)
print(f"SAM 3D Body: {len(TODO)} clips in {(time.time() - t0) / 60:.1f} min; kicker in {M3[done].mean():.1%} of the frames, "
      f"{sum(FAIL)} failed", flush=True)
M3[~M3.any(1)] = True                                # clips without a kicker box keep an all-zero sequence
np.savez_compressed(f"{OUT}/q4_j3d_feats.npz", clip=C["clip"].values, x=X3.astype(np.float16), mask=M3, ntok=DTOK)
ESTS.clear()
torch.cuda.set_device(0)
torch.cuda.empty_cache()
""")

md(r"""
## 3. GRU over the five frames
""")

code(gru_src.replace('run_gru("J", XJ, MJ, "q4_j_probs.npz")',
                     'run_gru("J3d", X3, M3, "q4_j3d_probs.npz")                    # pose token + 3D body\n'
                     'run_gru("J3dp", X3[..., DTOK:], M3, "q4_j3dp_probs.npz")      # the explicit 3D body only'))

notebook(cells, "q4_last5_j3d.ipynb", gpu=True)

# J3dh: the same run with SAM 3D Body's other checkpoint (ViT-H backbone instead of DINOv3)
j3d_cells = copy.deepcopy(cells)
J3DH_REPS = (('REPO = "facebook/sam-3d-body-dinov3"', 'REPO = "facebook/sam-3d-body-vith"'),
             ("q4_j3d_probs.npz", "q4_j3dh_probs.npz"), ("q4_j3dp_probs.npz", "q4_j3dph_probs.npz"),
             ("q4_j3d_feats.npz", "q4_j3dh_feats.npz"),
             ('run_gru("J3d", X3', 'run_gru("J3dh", X3'), ('run_gru("J3dp", X3', 'run_gru("J3dph", X3'),
             ("# Q4 · Step 11c — J3d: frozen SAM 3D Body on the kicker over the last five frames + GRU",
              "# Q4 · Step 11e — J3dh: step 11c with SAM 3D Body's ViT-H checkpoint (`facebook/sam-3d-body-vith`)"))
for old, new in J3DH_REPS:
    assert sum(c.source.count(old) for c in j3d_cells) >= 1, old
    for c in j3d_cells:
        c.source = c.source.replace(old, new)
notebook(j3d_cells, "q4_last5_j3dh.ipynb", gpu=True)

# =============================================================================================== q4_j3d_grid
# Step 11f: SAM 3D Body again, on a fixed-time grid. The kicker's frames 40 ms apart back to -0.20 s (only the frames
# step 11c does not have are run), the kicker's last frame from its mirror image too, and the goalkeeper's last four grid
# points in a canonical orientation. GRUs on the grids: J3dt / J3dtp (kicker), K3d / K3dp (goalkeeper).
load_src = next(c.source for c in cells if "def load_all" in c.source)
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Q4 · Step 11f — SAM 3D Body on a 40 ms grid: the kicker back to −0.20 s, and the goalkeeper

Step 11c ran SAM 3D Body on the kicker's last five **native** frames: 0.08 s of movement at 60 fps, 0.20 s at 25 fps, so neither the GRU (J3d) nor the geometry's velocities (G3) see the same stretch of time in every clip. This notebook puts both players on a **fixed-time grid**, 40 ms apart (the native spacing at 25 fps; a grid point takes the nearest native frame):

* the **kicker** at 0, −0.04, …, −0.20 s (six points). Frames that step 11c already has (the last five native ones) are reused; only the earlier frames of the 30/50/60 fps clips are run. The last frame is also run on its **mirror image**, a second, independent estimate of the body at contact;
* the **goalkeeper** at 0, −0.04, −0.08, −0.12 s, in a canonical orientation (every clip mirrored so that the kicker is to the left of the goalkeeper in the image), which the 2D keeper features never had in 3D: the lean towards or away from the camera.

Same features per frame as step 11c (pose token, 70 3D keypoints, global rotation, body pose parameters). Then the step-11 GRU on the grids: **J3dt** / **J3dtp** for the kicker (all features / explicit 3D body), **K3d** / **K3dp** for the goalkeeper. Inputs: the competition data, **q4_extract**, **q4_pose**, **q4_last5_j3d** (`q4_j3d_feats.npz`); the Kaggle secret `HF_TOKEN`. Outputs: `q4_j3d_grid.npz` (all the features) and `q4_j3dt_probs.npz`, `q4_j3dtp_probs.npz`, `q4_k3d_probs.npz`, `q4_k3dp_probs.npz`. GPU, about an hour.
""")
cells.append(nbf.v4.new_code_cell(setup_src))
cells.append(nbf.v4.new_code_cell(frames_src))
md(r"""
## 1. Access check, then one SAM 3D Body copy per GPU
""")
cells.append(nbf.v4.new_code_cell(load_src))

md(r"""
## 2. The grid, and the frames still to run
""")
code(r"""
GDT, NK, NG = 0.04, 6, 4                             # a 40 ms grid: the kicker at 0 .. -0.20 s (6 points), the goalkeeper at 0 .. -0.12 s (4)
NB = 13                                              # native frames read from the end: 0.2 s at 60 fps = 12 frames back
NL = NB                                              # read_last keeps the last NL frames
z3 = np.load(find_one("q4_j3d_feats.npz"), allow_pickle=True)
o3 = pd.Series(np.arange(len(z3["clip"])), index=z3["clip"]).reindex(C["clip"]).values
X5, M5, DTOK = z3["x"][o3].astype(np.float32), z3["mask"][o3], int(z3["ntok"])
M5 &= ~(X5 == 0).all(2)                              # step 11c marked clips without any kicker box as all-valid zeros
NL5, D3 = X5.shape[1], X5.shape[2]
B0 = np.stack([boxes_at(i, [0.0])[:, 0] for i in range(N)])              # (N, 2, 4): both boxes in the last frame
cx = lambda b: (b[..., 0] + b[..., 2]) / 2
SIDE = np.where(cx(B0[:, 1]) >= cx(B0[:, 0]), 1.0, -1.0).astype(np.float32)   # +1: the goalkeeper right of the kicker
KFLIP = SIDE < 0                                     # goalkeeper canonical orientation: mirror so that the kicker is to his left in the image
grid_idx = lambda fps, n: [min(int(round(GDT * k * fps)), NB - 1) for k in range(n)]


def frames_of(i):
    # the native frame of every grid point; jobs = frames still to run: the kicker's grid points before step 11c's
    # five frames, the kicker's last frame mirrored ("m"), the goalkeeper's four points ("g")
    try:
        frames, fps = read_last(PATHS[i], float(C["fps"].iloc[i]))
    except Exception:
        frames = None
    if frames is None:
        return i, None
    W = frames[0].shape[1]
    idx_k, idx_g = grid_idx(fps, NK), grid_idx(fps, NG)
    need = {("k", j) for j in idx_k if j >= NL5} | {("m", 0)} | {("g", j) for j in idx_g}
    jobs = []
    for role, j in sorted(need):
        B = boxes_at(i, [j / fps])[0 if role in "km" else 1][0]
        if not np.isfinite(B[0]):
            continue
        im = cv2.cvtColor(frames[-1 - j], cv2.COLOR_BGR2RGB)
        flip = bool(UNI[i]) != (role == "m") if role in "km" else bool(KFLIP[i])
        if flip:
            im = np.ascontiguousarray(im[:, ::-1])
            B = [W - B[2], B[1], W - B[0], B[3]]
        jobs.append((role, j, im, np.asarray(B, np.float32)))
    return i, (fps, idx_k, idx_g, jobs)


def set_dtype(g, dt):
    torch.cuda.set_device(g)
    m = ESTS[g].model
    if dt == torch.float32:
        m.backbone.float()
    else:
        m._set_fp16(m.backbone, dt)                  # the model's own conversion: norm layers stay in fp32
    m.backbone_dtype = dt


def timed(g):
    torch.cuda.set_device(g)
    body(g, *SAMPLES[0])                             # warm-up
    t = time.time()
    out = [body(g, im, b) for im, b in SAMPLES]
    return out, (time.time() - t) / len(SAMPLES)


# precision, as in step 11c: fp16 is kept only if it matches fp32 on sample frames (goalkeeper and mirrored kicker ones)
SAMPLES = []
for i in TODO[:60]:
    _, pack = frames_of(i)
    if pack is not None:
        SAMPLES += [(im, B) for role, j, im, B in pack[3] if role in "gm"][:2]
    if len(SAMPLES) >= 8:
        break
for g in range(NGPU):
    set_dtype(g, torch.float32)
ref, sec = timed(0)
assert len(vec(ref[0])) == D3 and len(ref[0][0]) == DTOK, (len(vec(ref[0])), D3, len(ref[0][0]), DTOK)
PREC, ok16 = torch.float32, False
if NGPU > 1:
    try:
        set_dtype(1, torch.float16)
        half, sec16 = timed(1)
        err = max(float(np.abs(a[1] - b[1]).max()) for a, b in zip(ref, half))
        finite = all(np.isfinite(vec(b)).all() for b in half)
        print(f"fp32 {sec:.2f} s per frame, fp16 {sec16:.2f} s; largest 3D keypoint difference fp16 vs fp32 {err:.3f}", flush=True)
        ok16 = finite and err < 0.05 and sec16 < sec
    except Exception as e:
        print(f"fp16 failed, staying in fp32: {repr(e)[:300]}", flush=True)
    if ok16:
        PREC, sec = torch.float16, sec16
        set_dtype(0, torch.float16)
    else:
        set_dtype(1, torch.float32)
est = np.mean([sum(j >= NL5 for j in grid_idx(f, NK)) + 1 + NG for f in C["fps"].values[TODO]])
print(f"backbone in {PREC}; {D3} features per frame ({DTOK} pose token); about {est:.1f} frames per clip -> "
      f"about {sec * est * len(TODO) / NGPU / 60:.0f} min for {len(TODO)} clips", flush=True)
""")

md(r"""
## 3. Extraction
""")
code(r"""
use = set(TODO)
XK, MK = np.zeros((N, NK, D3), np.float32), np.zeros((N, NK), bool)
XM0, MM0 = np.zeros((N, D3), np.float32), np.zeros(N, bool)
XG, MG = np.zeros((N, NG, D3), np.float32), np.zeros((N, NG), bool)
FPS, IDXK, IDXG = np.zeros(N, np.float32), np.zeros((N, NK), np.int16), np.zeros((N, NG), np.int16)
DONE, FAIL = np.zeros(N, bool), [0] * NGPU


def prefetch(items, depth=3):
    # reads the next clips while the GPU works
    q = queue.Queue(depth)

    def run():
        for i in items:
            try:
                q.put(frames_of(i))
            except Exception:
                q.put((i, None))
        q.put(None)

    threading.Thread(target=run, daemon=True).start()
    while (x := q.get()) is not None:
        yield x


def worker(g, clips):
    torch.cuda.set_device(g)
    for n, (i, pack) in enumerate(prefetch(clips)):
        if pack is not None:
            fps, idx_k, idx_g, jobs = pack
            FPS[i], IDXK[i], IDXG[i] = fps, idx_k, idx_g
            got = {}
            for role, j, im, B in jobs:
                try:
                    got[(role, j)] = vec(body(g, im, B))
                except Exception as e:
                    FAIL[g] += 1
                    if FAIL[g] <= 3:
                        print(f"GPU {g}: clip {i} {role}{j} failed: {repr(e)[:300]}", flush=True)
            for k, j in enumerate(idx_k):
                if j < NL5:                          # step 11c's frame: its index t runs oldest -> newest
                    XK[i, k], MK[i, k] = X5[i, NL5 - 1 - j], M5[i, NL5 - 1 - j]
                elif ("k", j) in got:
                    XK[i, k], MK[i, k] = got[("k", j)], True
            if ("m", 0) in got:
                XM0[i], MM0[i] = got[("m", 0)], True
            for k, j in enumerate(idx_g):
                if ("g", j) in got:
                    XG[i, k], MG[i, k] = got[("g", j)], True
        DONE[i] = True
        if g == 0 and (n + 1) % 50 == 0:
            print(f"SAM 3D Body grid: {int(DONE.sum())}/{len(TODO)} clips, {(time.time() - t0) / 60:.1f} min, "
                  f"{sum(FAIL)} failed frames", flush=True)


t0 = time.time()
threads = [threading.Thread(target=worker, args=(g, TODO[g::NGPU])) for g in range(NGPU)]
for th in threads:
    th.start()
for th in threads:
    th.join()
left = [i for i in TODO if not DONE[i]]
if left:                                             # a worker stopped early: finish its clips on GPU 0
    print(f"{len(left)} clips left over, finishing them on GPU 0", flush=True)
    worker(0, left)
done = np.array(TODO)
kp = lambda x: x[..., DTOK:DTOK + 210].reshape(x.shape[:-1] + (70, 3))
both = done[MM0[done] & MK[done, 0]]
MHR = ["nose", "left-eye", "right-eye", "left-ear", "right-ear", "left-shoulder", "right-shoulder", "left-elbow", "right-elbow",
       "left-hip", "right-hip", "left-knee", "right-knee", "left-ankle", "right-ankle", "left-big-toe-tip", "left-small-toe-tip",
       "left-heel", "right-big-toe-tip", "right-small-toe-tip", "right-heel"] + \
      [f"right-{f}-{p}" for f in ("thumb", "index", "middle", "ring", "pinky") for p in ("tip", "first-joint", "second-joint", "third-joint")] + \
      ["right-wrist"] + \
      [f"left-{f}-{p}" for f in ("thumb", "index", "middle", "ring", "pinky") for p in ("tip", "first-joint", "second-joint", "third-joint")] + \
      ["left-wrist", "left-olecranon", "right-olecranon", "left-cubital-fossa", "right-cubital-fossa", "left-acromion", "right-acromion", "neck"]
J = {n: i for i, n in enumerate(MHR)}
FLIP70 = np.array([J[n.replace("left-", "@").replace("right-", "left-").replace("@", "right-")] for n in MHR])
km = kp(XM0[both])[:, FLIP70] * np.array([-1, 1, 1], np.float32)             # the mirror-image estimate, mirrored back
noise = np.abs(km - kp(XK[both, 0])).mean()
print(f"SAM 3D Body grid: {len(TODO)} clips in {(time.time() - t0) / 60:.1f} min, {sum(FAIL)} failed frames | "
      f"kicker at {MK[done].mean():.1%} of the grid points (new frames {np.mean([(j >= NL5) for j in IDXK[done].ravel()]):.1%} "
      f"of them), mirrored last frame {MM0[done].mean():.1%}, goalkeeper at {MG[done].mean():.1%} | "
      f"mean |direct - mirror-image| 3D keypoint difference in the last frame {noise:.3f} (bodies scaled to unit mean radius)", flush=True)
np.savez_compressed(f"{OUT}/q4_j3d_grid.npz", clip=C["clip"].values, xk=XK.astype(np.float16), mk=MK,
                    xm0=XM0.astype(np.float16), mm0=MM0, xg=XG.astype(np.float16), mg=MG, kflip=KFLIP, side=SIDE,
                    fps=FPS, idxk=IDXK, idxg=IDXG, ntok=DTOK, dt=GDT)
ESTS.clear()
torch.cuda.set_device(0)
torch.cuda.empty_cache()
""")

md(r"""
## 4. GRUs on the grids
""")
code(r"""
class SeqNet(nn.Module):
    def __init__(self, d_in, d=128):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Dropout(0.3), nn.Linear(d_in, d), nn.GELU(), nn.Dropout(0.2))
        self.gru = nn.GRU(d, d, num_layers=1, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * d, 1)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * d, 6))

    def forward(self, x, mask):
        h, _ = self.gru(self.inp(x))
        a = self.att(h).squeeze(-1).masked_fill(~mask, -1e4).softmax(1)
        o = self.head((h * a[..., None]).sum(1))
        return o[:, :3], o[:, 3:]


def gru_fit_predict(X, M, tr, te, flipped, w=(0.7, 0.3), seeds=(0, 1, 2, 3, 4, 5), epochs=40, bs=64, lr=1e-3):
    # flipped: the clips whose features are in a mirrored orientation (their labels are mirrored for training and the
    # predictions mirrored back); w: loss weights of the kick and goalkeeper heads
    Yk = np.where(flipped, FLIP[np.clip(yk, 0, 2)], yk)[tr]
    Yg = np.where(flipped, FLIP[np.clip(yg, 0, 2)], yg)[tr]
    mu, sd = X[tr][M[tr]].mean(0), X[tr][M[tr]].std(0) + 1e-6
    norm = lambda a: torch.from_numpy(((a - mu) / sd).astype(np.float32))
    Xt, Mt = norm(X[tr]), torch.from_numpy(M[tr])
    Yk, Yg = torch.from_numpy(Yk.astype(np.int64)), torch.from_numpy(Yg.astype(np.int64))
    pk, pg = np.zeros((len(te), 3)), np.zeros((len(te), 3))
    for seed in seeds:
        torch.manual_seed(seed)
        m = SeqNet(X.shape[-1]).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(Xt) / bs)), pct_start=0.1)
        m.train()
        for ep in range(epochs):
            perm = torch.randperm(len(Xt))
            for s in range(0, len(Xt), bs):
                b = perm[s:s + bs]
                x = Xt[b].to(DEVICE)
                lk, lg = m(x + 0.05 * torch.randn_like(x), Mt[b].to(DEVICE))
                loss = w[0] * F.cross_entropy(lk, Yk[b].to(DEVICE), label_smoothing=0.1) \
                    + w[1] * F.cross_entropy(lg, Yg[b].to(DEVICE), label_smoothing=0.1)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        m.eval()
        with torch.no_grad():
            a, b = m(norm(X[te]).to(DEVICE), torch.from_numpy(M[te]).to(DEVICE))
            pk += a.softmax(1).cpu().numpy() / len(seeds)
            pg += b.softmax(1).cpu().numpy() / len(seeds)
    back = flipped[te]
    pk[back], pg[back] = pk[back][:, FLIP], pg[back][:, FLIP]
    return pk, pg


def run_gru(name, X, M, fn, flipped, **kw):
    M = M.copy()
    M[~M.any(1)] = True                              # clips without the player keep an all-zero sequence
    PK, PG = np.zeros((N, 3)), np.zeros((N, 3))
    trp, tq = np.array([i for i in P if i in use]), np.array([i for i in Q if i in use])
    t0 = time.time()
    for f, (tr, va) in enumerate(FOLDS):
        tr, va = np.array([i for i in tr if i in use]), np.array([i for i in va if i in use])
        if len(va) == 0 or len(tr) < 8:
            continue
        PK[va], PG[va] = gru_fit_predict(X, M, tr, va, flipped, **kw)
        ak, ag = (PK[va].argmax(1) == yk[va]).mean(), (PG[va].argmax(1) == yg[va]).mean()
        print(f"{name} fold {f + 1}: kick {ak:.3f}, keeper {ag:.3f}, score {0.7 * ak + 0.3 * ag:.4f}", flush=True)
    PK[tq], PG[tq] = gru_fit_predict(X, M, trp, tq, flipped, **kw)
    ak, ag = (PK[trp].argmax(1) == yk[trp]).mean(), (PG[trp].argmax(1) == yg[trp]).mean()
    print(f"{name} out-of-fold: kick {ak:.4f}, keeper {ag:.4f}, score {0.7 * ak + 0.3 * ag:.4f} on {len(trp)} clips "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    np.savez_compressed(f"{OUT}/{fn}", clip=C["clip"].values, kick=PK, keeper=PG)


run_gru("J3dt", XK, MK, "q4_j3dt_probs.npz", UNI)                              # kicker, 40 ms grid, all features
run_gru("J3dtp", XK[..., DTOK:], MK, "q4_j3dtp_probs.npz", UNI)                # kicker, explicit 3D body only
run_gru("K3d", XG, MG, "q4_k3d_probs.npz", KFLIP, w=(0.2, 0.8))                # goalkeeper, all features
run_gru("K3dp", XG[..., DTOK:], MG, "q4_k3dp_probs.npz", KFLIP, w=(0.2, 0.8))  # goalkeeper, explicit 3D body only
""")
notebook(cells, "q4_j3d_grid.ipynb", gpu=True)

# =============================================================================================== q4_j3d_gru2
# Step 11d: the GRU of step 11c again on the saved SAM 3D Body features: six seeds instead of three, and a
# keypoints-only model with mirror augmentation. No extraction: reads q4_j3d_feats.npz.
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Q4 · Step 11d — J3d again: more seeds, and a keypoints-only GRU with mirror augmentation

Step 11c kept SAM 3D Body's features of the kicker in the last five frames (`q4_j3d_feats.npz`: the decoder's 1024-d pose token, 70 3D keypoints, the global rotation and the 133 body pose parameters). Its GRU folds swing between 0.63 and 0.71 kick accuracy with three seeds, so this notebook retrains the same GRU with **six seeds** (**J3d6**: all features; **J3dp6**: the explicit body only) and adds **J3km**, a GRU on the 70 3D keypoints alone trained with **mirror augmentation** (the mirrored body — x negated, left and right joints swapped — with the mirrored label; the two orientations are averaged at test time). Same source-grouped folds as every other step. Inputs: the competition data, **q4_extract**, **q4_pose** and **q4_last5_j3d**. Outputs: `q4_j3d6_probs.npz`, `q4_j3dp6_probs.npz`, `q4_j3km_probs.npz`. GPU, about 10 minutes.
""")
cells.append(nbf.v4.new_code_cell(setup_src))

code(r"""
z3 = np.load(find_one("q4_j3d_feats.npz"), allow_pickle=True)
o3 = pd.Series(np.arange(len(z3["clip"])), index=z3["clip"]).reindex(C["clip"]).values
X3, M3, DTOK = z3["x"][o3].astype(np.float32), z3["mask"][o3], int(z3["ntok"])
NL = X3.shape[1]
MHR = ["nose", "left-eye", "right-eye", "left-ear", "right-ear", "left-shoulder", "right-shoulder", "left-elbow", "right-elbow",
       "left-hip", "right-hip", "left-knee", "right-knee", "left-ankle", "right-ankle", "left-big-toe-tip", "left-small-toe-tip",
       "left-heel", "right-big-toe-tip", "right-small-toe-tip", "right-heel"] + \
      [f"right-{f}-{p}" for f in ("thumb", "index", "middle", "ring", "pinky") for p in ("tip", "first-joint", "second-joint", "third-joint")] + \
      ["right-wrist"] + \
      [f"left-{f}-{p}" for f in ("thumb", "index", "middle", "ring", "pinky") for p in ("tip", "first-joint", "second-joint", "third-joint")] + \
      ["left-wrist", "left-olecranon", "right-olecranon", "left-cubital-fossa", "right-cubital-fossa", "left-acromion", "right-acromion", "neck"]
J = {n: i for i, n in enumerate(MHR)}
FLIP70 = np.array([J[n.replace("left-", "@").replace("right-", "left-").replace("@", "right-")] for n in MHR])
XK = X3[:, :, DTOK:DTOK + 210]                        # the 70 keypoints (x right, y down, z depth), centred and scaled


def mirror_kp(x):                                    # (..., 210): the mirrored body
    k = x.reshape(x.shape[:-1] + (70, 3))[..., FLIP70, :] * np.array([-1, 1, 1], np.float32)
    return k.reshape(x.shape)


use = set(TODO)
print(f"features {X3.shape} ({DTOK} pose token + {X3.shape[-1] - DTOK} explicit), keypoints {XK.shape}, "
      f"kicker in {M3.mean():.1%} of the frames")
""")

code(r"""
class SeqNet(nn.Module):
    def __init__(self, d_in, d=128):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Dropout(0.3), nn.Linear(d_in, d), nn.GELU(), nn.Dropout(0.2))
        self.gru = nn.GRU(d, d, num_layers=1, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * d, 1)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * d, 6))

    def forward(self, x, mask):
        h, _ = self.gru(self.inp(x))
        a = self.att(h).squeeze(-1).masked_fill(~mask, -1e4).softmax(1)
        o = self.head((h * a[..., None]).sum(1))
        return o[:, :3], o[:, 3:]


def gru_fit_predict(X, M, tr, te, seeds=(0, 1, 2, 3, 4, 5), epochs=40, bs=64, lr=1e-3, mirror=None):
    # trains on the one-foot representation; mirror: a function giving the mirrored features -> augmentation + TTA
    Xtr, Mtr, Yk, Yg = X[tr], M[tr], YKU[tr], YGU[tr]
    if mirror is not None:
        Xtr, Mtr = np.concatenate([Xtr, mirror(Xtr)]), np.concatenate([Mtr, Mtr])
        Yk, Yg = np.r_[Yk, FLIP[np.clip(Yk, 0, 2)]], np.r_[Yg, FLIP[np.clip(Yg, 0, 2)]]
    mu, sd = Xtr[Mtr].mean(0), Xtr[Mtr].std(0) + 1e-6
    norm = lambda a: torch.from_numpy(((a - mu) / sd).astype(np.float32))
    Xt, Mt = norm(Xtr), torch.from_numpy(Mtr)
    Yk, Yg = torch.from_numpy(Yk.astype(np.int64)), torch.from_numpy(Yg.astype(np.int64))
    views = [(X[te], False)] + ([(mirror(X[te]), True)] if mirror is not None else [])
    pk, pg = np.zeros((len(te), 3)), np.zeros((len(te), 3))
    for seed in seeds:
        torch.manual_seed(seed)
        m = SeqNet(X.shape[-1]).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(Xt) / bs)), pct_start=0.1)
        m.train()
        for ep in range(epochs):
            perm = torch.randperm(len(Xt))
            for s in range(0, len(Xt), bs):
                b = perm[s:s + bs]
                x = Xt[b].to(DEVICE)
                lk, lg = m(x + 0.05 * torch.randn_like(x), Mt[b].to(DEVICE))
                loss = 0.7 * F.cross_entropy(lk, Yk[b].to(DEVICE), label_smoothing=0.1) \
                    + 0.3 * F.cross_entropy(lg, Yg[b].to(DEVICE), label_smoothing=0.1)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        m.eval()
        with torch.no_grad():
            for Xv, flipped in views:
                a, b = m(norm(Xv).to(DEVICE), torch.from_numpy(M[te]).to(DEVICE))
                a, b = a.softmax(1).cpu().numpy(), b.softmax(1).cpu().numpy()
                if flipped:
                    a, b = a[:, FLIP], b[:, FLIP]
                pk += a / len(seeds) / len(views)
                pg += b / len(seeds) / len(views)
    back = UNI[te]
    pk[back], pg[back] = pk[back][:, FLIP], pg[back][:, FLIP]
    return pk, pg


def run_gru(name, X, M, fn, **kw):
    PK, PG = np.zeros((N, 3)), np.zeros((N, 3))
    trp, tq = np.array([i for i in P if i in use]), np.array([i for i in Q if i in use])
    t0 = time.time()
    for f, (tr, va) in enumerate(FOLDS):
        tr, va = np.array([i for i in tr if i in use]), np.array([i for i in va if i in use])
        if len(va) == 0 or len(tr) < 8:
            continue
        PK[va], PG[va] = gru_fit_predict(X, M, tr, va, **kw)
        ak, ag = (PK[va].argmax(1) == yk[va]).mean(), (PG[va].argmax(1) == yg[va]).mean()
        print(f"{name} fold {f + 1}: kick {ak:.3f}, keeper {ag:.3f}, score {0.7 * ak + 0.3 * ag:.4f}", flush=True)
    PK[tq], PG[tq] = gru_fit_predict(X, M, trp, tq, **kw)
    ak, ag = (PK[trp].argmax(1) == yk[trp]).mean(), (PG[trp].argmax(1) == yg[trp]).mean()
    print(f"{name} out-of-fold: kick {ak:.4f}, keeper {ag:.4f}, score {0.7 * ak + 0.3 * ag:.4f} on {len(trp)} clips "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    np.savez_compressed(f"{OUT}/{fn}", clip=C["clip"].values, kick=PK, keeper=PG)


run_gru("J3d6", X3, M3, "q4_j3d6_probs.npz")                        # pose token + 3D body, six seeds
run_gru("J3dp6", X3[..., DTOK:], M3, "q4_j3dp6_probs.npz")          # the explicit 3D body only, six seeds
run_gru("J3km", XK, M3, "q4_j3km_probs.npz", mirror=mirror_kp)      # keypoints only, mirror augmentation + TTA
""")
notebook(cells, "q4_j3d_gru2.ipynb", gpu=True)

# =============================================================================================== q4_j3d_sweep
# Step 11g: what else the saved SAM 3D Body features can give — GRU variants (width, dropout, length of training, PCA on
# the pose token, two layers), a pooled MLP and a linear model, all on the same folds. CPU is enough: small models, 1300 clips.
loader_src = next(c.source for c in cells if "def mirror_kp" in c.source)
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Q4 · Step 11g — J3d variants: how much the model on top of SAM 3D Body matters

Step 11c/11d trained one bi-GRU (width 128, 40 epochs, six seeds) on SAM 3D Body's features of the kicker in the last five frames (`q4_j3d_feats.npz`). Its folds swing between 0.63 and 0.71, which suggests the 1370 features per frame are many for ~1000 training clips. This notebook keeps the data and the folds and varies the model: GRU width 64 / 128 / 256, heavier dropout and input noise, 80 epochs at a lower learning rate, the pose token reduced to 64 PCA directions (fitted on the training fold), two GRU layers, a pooled MLP (mean over the frames + the last frame, no recurrence) and a plain logistic regression on the same pooled features. Every variant writes its probabilities (`q4_j3ds*_probs.npz`, `q4_j3dl*_probs.npz`) so the stack can take the useful ones. Inputs: the competition data, **q4_extract**, **q4_pose**, **q4_last5_j3d**. CPU, about 40 minutes.
""")
cells.append(nbf.v4.new_code_cell(setup_src))
cells.append(nbf.v4.new_code_cell(loader_src))

code(r"""
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
torch.set_num_threads(max(1, os.cpu_count() or 1))


class SeqNet(nn.Module):
    def __init__(self, d_in, d=128, layers=1, p_in=0.3, p_h=0.2, p_out=0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Dropout(p_in), nn.Linear(d_in, d), nn.GELU(), nn.Dropout(p_h))
        self.gru = nn.GRU(d, d, num_layers=layers, batch_first=True, bidirectional=True, dropout=p_h if layers > 1 else 0.0)
        self.att = nn.Linear(2 * d, 1)
        self.head = nn.Sequential(nn.Dropout(p_out), nn.Linear(2 * d, 6))

    def forward(self, x, mask):
        h, _ = self.gru(self.inp(x))
        a = self.att(h).squeeze(-1).masked_fill(~mask, -1e4).softmax(1)
        o = self.head((h * a[..., None]).sum(1))
        return o[:, :3], o[:, 3:]


class PoolNet(nn.Module):                            # no recurrence: the mean over the frames and the last frame
    def __init__(self, d_in, d=128, p_in=0.3, p_h=0.2, p_out=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(2 * d_in), nn.Dropout(p_in), nn.Linear(2 * d_in, d), nn.GELU(), nn.Dropout(p_h),
                                 nn.Linear(d, d), nn.GELU(), nn.Dropout(p_out), nn.Linear(d, 6))

    def forward(self, x, mask):
        m = mask[..., None].float()
        mean = (x * m).sum(1) / m.sum(1).clamp(min=1)
        o = self.net(torch.cat([mean, x[:, -1]], 1))
        return o[:, :3], o[:, 3:]


def fit_predict(X, M, tr, te, net="gru", seeds=(0, 1, 2, 3, 4, 5), epochs=40, bs=64, lr=1e-3, noise=0.05, wd=0.05, pca=0, **net_kw):
    # trains on the one-foot representation, returns probabilities in the clip's own orientation
    Xtr, Xte = X[tr], X[te]
    if pca:                                          # the pose token reduced to `pca` directions fitted on the training fold
        pc = PCA(pca, random_state=0).fit(Xtr[:, :, :DTOK][M[tr]])
        red = lambda a: np.concatenate([pc.transform(a[:, :, :DTOK].reshape(-1, DTOK)).reshape(a.shape[0], a.shape[1], pca),
                                        a[:, :, DTOK:]], 2)
        Xtr, Xte = red(Xtr), red(Xte)
    mu, sd = Xtr[M[tr]].mean(0), Xtr[M[tr]].std(0) + 1e-6
    norm = lambda a: torch.from_numpy(((a - mu) / sd).astype(np.float32))
    Xt, Mt = norm(Xtr), torch.from_numpy(M[tr])
    Yk, Yg = torch.from_numpy(YKU[tr].astype(np.int64)), torch.from_numpy(YGU[tr].astype(np.int64))
    pk, pg = np.zeros((len(te), 3)), np.zeros((len(te), 3))
    for seed in seeds:
        torch.manual_seed(seed)
        m = (SeqNet if net == "gru" else PoolNet)(Xt.shape[-1], **net_kw).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(Xt) / bs)), pct_start=0.1)
        m.train()
        for ep in range(epochs):
            perm = torch.randperm(len(Xt))
            for s in range(0, len(Xt), bs):
                b = perm[s:s + bs]
                x = Xt[b].to(DEVICE)
                lk, lg = m(x + noise * torch.randn_like(x), Mt[b].to(DEVICE))
                loss = 0.7 * F.cross_entropy(lk, Yk[b].to(DEVICE), label_smoothing=0.1) \
                    + 0.3 * F.cross_entropy(lg, Yg[b].to(DEVICE), label_smoothing=0.1)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        m.eval()
        with torch.no_grad():
            a, b = m(norm(Xte).to(DEVICE), torch.from_numpy(M[te]).to(DEVICE))
            pk += a.softmax(1).cpu().numpy() / len(seeds)
            pg += b.softmax(1).cpu().numpy() / len(seeds)
    back = UNI[te]
    pk[back], pg[back] = pk[back][:, FLIP], pg[back][:, FLIP]
    return pk, pg


def linear_fit_predict(X, M, tr, te, C_reg=0.01):
    # logistic regression on the last frame and the mean over the frames, standardised on the training fold
    m = M[..., None].astype(np.float32)
    pooled = lambda a, mm: np.concatenate([a[:, -1], (a * mm).sum(1) / np.maximum(mm.sum(1), 1)], 1)
    Ftr, Fte = pooled(X[tr], m[tr]), pooled(X[te], m[te])
    sc = StandardScaler().fit(Ftr)
    out = []
    for y in (YKU, YGU):
        model = LogisticRegression(C=C_reg, max_iter=3000).fit(sc.transform(Ftr), y[tr].astype(int))
        p = np.zeros((len(te), 3))
        p[:, model.classes_.astype(int)] = model.predict_proba(sc.transform(Fte))
        out.append(p)
    pk, pg = out
    back = UNI[te]
    pk[back], pg[back] = pk[back][:, FLIP], pg[back][:, FLIP]
    return pk, pg


def run(name, X, M, fn, fp, **kw):
    PK, PG = np.zeros((N, 3)), np.zeros((N, 3))
    trp, tq = np.array([i for i in P if i in use]), np.array([i for i in Q if i in use])
    t0, folds = time.time(), []
    for f, (tr, va) in enumerate(FOLDS):
        tr, va = np.array([i for i in tr if i in use]), np.array([i for i in va if i in use])
        if len(va) == 0 or len(tr) < 8:
            continue
        PK[va], PG[va] = fp(X, M, tr, va, **kw)
        folds.append((PK[va].argmax(1) == yk[va]).mean())
    PK[tq], PG[tq] = fp(X, M, trp, tq, **kw)
    ak, ag = (PK[trp].argmax(1) == yk[trp]).mean(), (PG[trp].argmax(1) == yg[trp]).mean()
    print(f"{name}: kick {ak:.4f} (folds {' '.join(f'{a:.3f}' for a in folds)}), keeper {ag:.4f}, "
          f"{(time.time() - t0) / 60:.1f} min", flush=True)
    np.savez_compressed(f"{OUT}/{fn}", clip=C["clip"].values, kick=PK, keeper=PG)
    return ak


RESULTS = {}
RESULTS["linear, C=0.01"] = run("Lin01", X3, M3, "q4_j3dl1_probs.npz", linear_fit_predict, C_reg=0.01)
RESULTS["linear, C=0.003"] = run("Lin003", X3, M3, "q4_j3dl2_probs.npz", linear_fit_predict, C_reg=0.003)
RESULTS["gru d128 (= J3d6)"] = run("J3ds0", X3, M3, "q4_j3ds0_probs.npz", fit_predict)
RESULTS["gru d64"] = run("J3ds1", X3, M3, "q4_j3ds1_probs.npz", fit_predict, d=64)
RESULTS["gru d256"] = run("J3ds2", X3, M3, "q4_j3ds2_probs.npz", fit_predict, d=256)
RESULTS["gru dropout 0.5, noise 0.1"] = run("J3ds3", X3, M3, "q4_j3ds3_probs.npz", fit_predict, p_in=0.5, p_h=0.3, p_out=0.5, noise=0.1)
RESULTS["gru 80 epochs, lr 5e-4"] = run("J3ds4", X3, M3, "q4_j3ds4_probs.npz", fit_predict, epochs=80, lr=5e-4)
RESULTS["gru pose token -> 64 PCA"] = run("J3ds5", X3, M3, "q4_j3ds5_probs.npz", fit_predict, pca=64)
RESULTS["gru 2 layers"] = run("J3ds6", X3, M3, "q4_j3ds6_probs.npz", fit_predict, layers=2)
RESULTS["pooled mlp"] = run("J3ds7", X3, M3, "q4_j3ds7_probs.npz", fit_predict, net="mlp")
print(pd.Series(RESULTS).sort_values(ascending=False).round(4).to_string())
""")
notebook(cells, "q4_j3d_sweep.ipynb", gpu=False)

# =============================================================================================== q4_nlf_grid
# Step 11h: a second, independent 3D body estimator (NLF, Sárándi & Pons-Moll 2024; SMPL output) on the same 40 ms grid
# as step 11f, both players, clip orientation. Features only (the geometry + CatBoost live in step 10e).
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Q4 · Step 11h — a second 3D body model: NLF on the 40 ms grid, both players

SAM 3D Body's hip and shoulder yaw turned out to be the strongest cues (step 10c/10d). A second, independently trained 3D estimator gives a second opinion on the same quantities, and where the two agree the geometry is more trustworthy. **NLF** (Neural Localizer Fields, Sárándi & Pons-Moll, NeurIPS 2024; the `nlf_l_multi` TorchScript release, for noncommercial research use) fits an SMPL body to a person box: 24 joints in 3D (camera coordinates, mm), the per-joint axis-angle pose, per-joint uncertainties and the 2D joints.

The same 40 ms grid as step 11f — the kicker at 0 … −0.20 s (six points), the goalkeeper at 0 … −0.12 s (four) — on the full-resolution frames in the **clip's own orientation** (mirroring is done later, algebraically, on the joints). Per person and frame: the SMPL joints (centred and scaled), the non-parametric joints, the 72 pose parameters, 24 uncertainties and the 2D joints relative to the box. Inputs: the competition data, **q4_extract**, **q4_pose**. Output: `q4_nlf_grid.npz`. GPU, about 30 minutes.
""")
cells.append(nbf.v4.new_code_cell(setup_src))
cells.append(nbf.v4.new_code_cell(frames_src))

md(r"""
## 1. NLF, one copy per GPU
""")
code(r"""
import threading, queue
NGPU = torch.cuda.device_count()
if NGPU == 0:
    raise RuntimeError("NLF needs a GPU")
NLF_PATH = "/tmp/nlf_l_multi.torchscript"
if not os.path.exists(NLF_PATH):                     # the release asset behind the project's short link
    subprocess.run(["wget", "-q", "-O", NLF_PATH, "https://bit.ly/nlf_l_pt"], check=True)
print(f"NLF weights: {os.path.getsize(NLF_PATH) / 1e9:.2f} GB", flush=True)
MODELS = []
for g in range(NGPU):
    torch.cuda.set_device(g)
    MODELS.append(torch.jit.load(NLF_PATH, map_location=f"cuda:{g}").eval())
torch.cuda.set_device(0)
print("batched methods:", [m for m in dir(MODELS[0]) if m.endswith("_batched")], flush=True)
KEEP = ("joints3d", "joints3d_nonparam", "pose", "joint_uncertainties", "joints2d")


BOXCOLS = [4]


def nlf(g, frames, boxes, naug):
    # frames: list of H x W x 3 uint8 RGB; boxes: one (n_i, 4) array per frame, x1 y1 x2 y2 in frame pixels.
    # One person per call: the SMPL fitter inside the model solves its shape step with a batched Cholesky that has no
    # CUDA kernel for a T4 (fails for two or more people at once).
    dev = f"cuda:{g}"
    outs = []
    for f, b in zip(frames, boxes):
        img = torch.from_numpy(f).permute(2, 0, 1).contiguous().to(dev)[None]
        per = []
        for row in b:
            xywh = np.array([[row[0], row[1], row[2] - row[0], row[3] - row[1]]], np.float32)
            if BOXCOLS[0] == 5:                      # some builds want a confidence column too
                xywh = np.c_[xywh, np.ones(1, np.float32)]
            with torch.inference_mode():
                o = MODELS[g].estimate_smpl_batched(img, [torch.as_tensor(xywh, device=dev)], num_aug=naug, model_name="smpl")
            per.append({k: o[k][0].float().cpu().numpy() for k in KEEP})
        outs.append({k: np.concatenate([p[k] for p in per]) for k in KEEP} if per else None)
    return {k: [o[k] if o is not None else np.zeros((0,), np.float32) for o in outs] for k in KEEP}


nlf_batch = nlf


def pack(o, t, p, box):
    # one person's features in one frame -> flat vector
    k3 = o["joints3d"][t][p].reshape(-1, 3)
    k3 = k3 - k3.mean(0)
    k3 = k3 / (np.linalg.norm(k3, axis=1).mean() + 1e-6)                  # shape, not size or distance
    kn = o["joints3d_nonparam"][t][p].reshape(-1, 3)
    kn = kn - kn.mean(0)
    kn = kn / (np.linalg.norm(kn, axis=1).mean() + 1e-6)
    j2 = (o["joints2d"][t][p].reshape(-1, 2) - box[:2]) / max(box[3] - box[1], 1.0)
    return np.concatenate([k3.ravel(), kn.ravel(), o["pose"][t][p].ravel(), o["joint_uncertainties"][t][p].ravel(), j2.ravel()]).astype(np.float32)
""")

md(r"""
## 2. The grid, a timing test, extraction
""")
code(r"""
GDT, NK, NG, NB = 0.04, 6, 4, 13                    # as in step 11f
NL = NB
G_POINTS = list(range(NG))
grid_idx = lambda fps, n: [min(int(round(GDT * k * fps)), NB - 1) for k in range(n)]


def frames_of(i):
    # the distinct native frames the grid needs, each with the boxes of the players present (kicker, goalkeeper)
    try:
        frames, fps = read_last(PATHS[i], float(C["fps"].iloc[i]))
    except Exception:
        frames = None
    if frames is None:
        return i, None
    idx_k, idx_g = grid_idx(fps, NK), grid_idx(fps, NG)
    idx_g_use = [idx_g[k] for k in G_POINTS]         # the goalkeeper's grid points still wanted (see the timing test)
    jobs = []
    for j in sorted(set(idx_k) | set(idx_g_use)):
        B = boxes_at(i, [j / fps])[:, 0]             # (2, 4): kicker, goalkeeper
        who = [p for p in range(2) if np.isfinite(B[p, 0]) and ((p == 0 and j in idx_k) or (p == 1 and j in idx_g_use))]
        if who:
            jobs.append((j, who, cv2.cvtColor(frames[-1 - j], cv2.COLOR_BGR2RGB), B[who].astype(np.float32)))
    return i, (fps, idx_k, idx_g, jobs)


import traceback
SAMPLES = []                                         # the jobs of a few clips
for i in TODO[:30]:
    _, p = frames_of(i)
    if p is not None and p[3]:
        SAMPLES.append(p[3])
    if len(SAMPLES) >= 3:
        break
j, who, im, B = SAMPLES[0][-1]
try:
    o = nlf_batch(0, [im], [B], 1)                   # warm-up + shapes
except Exception as e:
    print(f"boxes as x y w h failed ({repr(e)[-300:]}); trying x y w h score", flush=True)
    BOXCOLS[0] = 5
    o = nlf_batch(0, [im], [B], 1)
D = len(pack(o, 0, 0, B[0]))
print("output shapes:", {k: o[k][0].shape for k in KEEP}, "->", D, "features per person and frame", flush=True)
times = {}
for naug in (1, 3):
    for rep in range(2):                             # the TorchScript executor profiles the first calls: time the second pass
        t = time.time()
        for jobs in SAMPLES:
            nlf(0, [jb[2] for jb in jobs], [jb[3] for jb in jobs], naug)
        times[naug] = (time.time() - t) / sum(len(jb[1]) for jobs in SAMPLES for jb in jobs)
NAUG = 3 if times[3] < 0.15 else 1                   # test-time augmentation only if the GPU budget allows it
eta = lambda: times[NAUG] * (NK + len(G_POINTS)) * len(TODO) / NGPU / 60
if eta() > 100:                                      # too slow: the goalkeeper at 0 and -0.04 s only
    G_POINTS = [0, 1]
print(f"seconds per person-frame: {times} -> num_aug {NAUG}; goalkeeper grid points {G_POINTS}; about {eta():.0f} min "
      f"for {len(TODO)} clips", flush=True)

use = set(TODO)
XK, MK = np.zeros((N, NK, D), np.float32), np.zeros((N, NK), bool)
XG, MG = np.zeros((N, NG, D), np.float32), np.zeros((N, NG), bool)
FPS, IDXK, IDXG = np.zeros(N, np.float32), np.zeros((N, NK), np.int16), np.zeros((N, NG), np.int16)
DONE, FAIL = np.zeros(N, bool), [0] * NGPU


def prefetch(items, depth=3):
    q = queue.Queue(depth)

    def run():
        for i in items:
            try:
                q.put(frames_of(i))
            except Exception:
                q.put((i, None))
        q.put(None)

    threading.Thread(target=run, daemon=True).start()
    while (x := q.get()) is not None:
        yield x


def worker(g, clips):
    torch.cuda.set_device(g)
    for n, (i, p) in enumerate(prefetch(clips)):
        if p is not None and p[3]:
            fps, idx_k, idx_g, jobs = p
            FPS[i], IDXK[i], IDXG[i] = fps, idx_k, idx_g
            try:
                o = nlf(g, [jb[2] for jb in jobs], [jb[3] for jb in jobs], NAUG)
                for t, (j, who, im, B) in enumerate(jobs):
                    for q_, p_ in enumerate(who):
                        f = pack(o, t, q_, B[q_])
                        if p_ == 0:
                            for k, jk in enumerate(idx_k):
                                if jk == j:
                                    XK[i, k], MK[i, k] = f, True
                        else:
                            for k, jg in enumerate(idx_g):
                                if jg == j:
                                    XG[i, k], MG[i, k] = f, True
            except Exception:
                FAIL[g] += 1
                if FAIL[g] <= 3:
                    print(f"GPU {g}: clip {i} failed: {traceback.format_exc()[-1200:]}", flush=True)
        DONE[i] = True
        if g == 0 and (n + 1) % 50 == 0:
            print(f"NLF grid: {int(DONE.sum())}/{len(TODO)} clips, {(time.time() - t0) / 60:.1f} min, {sum(FAIL)} failed clips", flush=True)


t0 = time.time()
threads = [threading.Thread(target=worker, args=(g, TODO[g::NGPU])) for g in range(NGPU)]
for th in threads:
    th.start()
for th in threads:
    th.join()
left = [i for i in TODO if not DONE[i]]
if left:
    print(f"{len(left)} clips left over, finishing them on GPU 0", flush=True)
    worker(0, left)
done = np.array(TODO)
print(f"NLF grid: {len(TODO)} clips in {(time.time() - t0) / 60:.1f} min, {sum(FAIL)} failed | kicker at {MK[done].mean():.1%} "
      f"of the grid points, goalkeeper at {MG[done].mean():.1%} | mean joint uncertainty kicker "
      f"{XK[done][MK[done]][:, 216:240].mean():.1f} mm, goalkeeper {XG[done][MG[done]][:, 216:240].mean():.1f} mm", flush=True)
np.savez_compressed(f"{OUT}/q4_nlf_grid.npz", clip=C["clip"].values, xk=XK.astype(np.float16), mk=MK, xg=XG.astype(np.float16), mg=MG,
                    fps=FPS, idxk=IDXK, idxg=IDXG, dt=GDT, layout="joints3d 72 | joints3d_nonparam 72 | pose 72 | uncertainty 24 | joints2d 48")
""")
notebook(cells, "q4_nlf_grid.ipynb", gpu=True)

# =============================================================================================== q4_last8_nlf
# Step 10e: G4 with the second 3D estimator's geometry (NLF, step 11h) — N5 = G2's 2D features + NLF geometry (the NLF
# counterpart of G4), G5 = G4's features + NLF geometry (both estimators). CPU, one notebook per model.
cells = copy.deepcopy(g4)
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))
cells[0].source = cells[0].source.replace("# Q4 · Step 10d — G4: 3D geometry on a fixed-time grid, for the kicker and the goalkeeper + CatBoost",
                                          "# Q4 · Step 10e — N5 / G5: the same geometry from a second 3D body model (NLF) + CatBoost") + r"""

**This notebook (step 10e):** step 11h ran a second, independently trained 3D body model, **NLF**, on the same 40 ms grid for both players. Its 24 SMPL joints are mapped onto the joint layout above (no heel in SMPL: the foot direction is toe − ankle), the parametric and non-parametric estimates averaged, and the same geometry is computed from them (`n5_*` for the kicker, `n5g_*` for the goalkeeper), plus NLF's mean joint uncertainty. **N5** = G2's 2D features + NLF geometry (the NLF counterpart of G4); **G5** = G4's features + NLF geometry (both estimators). Extra input: **q4_nlf_grid** (`q4_nlf_grid.npz`); **q4_last8_3dg** (`q4_g4_probs.npz`) for the comparison only. Outputs: `q4_n5_probs.npz` or `q4_g5_probs.npz`.
"""
cat_cell = cells.pop()                               # G4's CatBoost cell, re-added below with column sets
cat_md = cells.pop()

md(r"""
## 2d. Both players' bodies from NLF
""")
code(r"""
zn = np.load(find_one("q4_nlf_grid.npz"), allow_pickle=True)
on = pd.Series(np.arange(len(zn["clip"])), index=zn["clip"]).reindex(C["clip"]).values
XKn, MKn, XGn, MGn = (zn[k][on] for k in ("xk", "mk", "xg", "mg"))
assert XKn.shape[1] == NK3 and XGn.shape[1] == NG3 and XKn.shape[-1] == 288, (XKn.shape, XGn.shape)
SMPL = {"left-hip": 1, "right-hip": 2, "left-knee": 4, "right-knee": 5, "left-ankle": 7, "right-ankle": 8, "left-big-toe-tip": 10,
        "right-big-toe-tip": 11, "left-heel": 7, "right-heel": 8, "neck": 12, "nose": 15, "left-shoulder": 16, "right-shoulder": 17,
        "left-elbow": 18, "right-elbow": 19, "left-wrist": 20, "right-wrist": 21}


def to70(x):
    # NLF's 24 SMPL joints (parametric and non-parametric estimates averaged) placed in the 70-joint layout of step 10c
    k = (x[..., :72].astype(np.float32).reshape(x.shape[:-1] + (24, 3)) + x[..., 72:144].astype(np.float32).reshape(x.shape[:-1] + (24, 3))) / 2
    out = np.full(x.shape[:-1] + (70, 3), np.nan, np.float32)
    for name, j in SMPL.items():
        out[..., J[name], :] = k[..., j, :]
    return out


K5, G5K = to70(XKn), to70(XGn)                       # clip orientation (step 11h mirrors nothing)
K5[~MKn], G5K[~MGn] = np.nan, np.nan
UNCK = np.where(MKn, XKn[..., 216:240].astype(np.float32).mean(-1), np.nan)          # mean joint uncertainty, mm
UNCG = np.where(MGn, XGn[..., 216:240].astype(np.float32).mean(-1), np.nan)


def feats5(i, mirror=False):
    sgn = -1.0 if mirror else 1.0
    ef = foot[i] * sgn
    K = K5[i, ::-1].copy()                           # oldest -> newest
    if mirror:
        K = K[:, FLIP70] * [-1, 1, 1]
    K = K * [SIDE[i] * sgn, 1, 1]                    # the goal at +x
    per = [one(K[t], ef) for t in range(NK3)]
    f = {}
    for k in range(3):
        for key, v in per[-1 - k].items():
            f[f"n5_{key}_t{k}"] = v
    span, span1 = GDT * (NK3 - 1), GDT
    for key in VEL:
        a, b, c = per[-1][key], per[0][key], per[-2][key]
        if key in ANG:
            f[f"n5_{key}_v"], f[f"n5_{key}_v1"] = wrap(a - b) / span, wrap(a - c) / span1
        else:
            f[f"n5_{key}_v"], f[f"n5_{key}_v1"] = (a - b) / span, (a - c) / span1
    f["n5_unc_t0"], f["n5_unc_mean"] = UNCK[i, 0], np.nanmean(UNCK[i]) if np.isfinite(UNCK[i]).any() else np.nan
    return f


def featsg5(i, mirror=False):
    sgn = -1.0 if mirror else 1.0
    K = G5K[i, ::-1].copy()
    if mirror:
        K = K[:, FLIP70] * [-1, 1, 1]
    K = K * [SIDE[i] * sgn, 1, 1]                    # the kicker at -x
    per = [oneg(K[t]) for t in range(NG3)]
    f = {}
    for k in range(3):
        for key, v in per[-1 - k].items():
            f[f"n5g_{key}_t{k}"] = v
    span, span1 = GDT * (NG3 - 1), GDT
    for key in GVEL:
        a, b, c = per[-1][key], per[0][key], per[-2][key]
        if key in GANG:
            f[f"n5g_{key}_v"], f[f"n5g_{key}_v1"] = wrap(a - b) / span, wrap(a - c) / span1
        else:
            f[f"n5g_{key}_v"], f[f"n5g_{key}_v1"] = (a - b) / span, (a - c) / span1
    f["n5g_unc_t0"] = UNCG[i, 0]
    return f


t0 = time.time()
N5X = pd.DataFrame([feats5(i) for i in range(N)]).astype(np.float32).replace([np.inf, -np.inf], np.nan)
N5M = pd.DataFrame([feats5(i, True) for i in range(N)]).astype(np.float32).replace([np.inf, -np.inf], np.nan)
N5U = pd.DataFrame(np.where(UNI[:, None], N5M.values, N5X.values), columns=N5X.columns)
NG5X = pd.DataFrame([featsg5(i) for i in range(N)]).astype(np.float32).replace([np.inf, -np.inf], np.nan)
NG5M = pd.DataFrame([featsg5(i, True) for i in range(N)]).astype(np.float32).replace([np.inf, -np.inf], np.nan)
NG5U = pd.DataFrame(np.where(UNI[:, None], NG5M.values, NG5X.values), columns=NG5X.columns)
FX, FM, FU = pd.concat([FX, N5X, NG5X], axis=1), pd.concat([FM, N5M, NG5M], axis=1), pd.concat([FU, N5U, NG5U], axis=1)
N5K, N5G = list(N5X.columns), list(NG5X.columns)
KCOLS0, GCOLS0 = [c for c in KCOLS if not c.startswith("d3_")], [c for c in GCOLS if not c.startswith("g3_")]
SETS = {"N5": (KCOLS0 + N5K, GCOLS0 + N5G), "G5": (KCOLS + N5K, GCOLS + N5G)}
agree = np.abs(wrap(FX["d3_hips_yaw_t0"].values - FX["n5_hips_yaw_t0"].values))
print(f"{len(N5K)} + {len(N5G)} NLF features in {time.time() - t0:.0f} s; NLF kicker at {MKn.mean():.1%} of the grid points, "
      f"goalkeeper {MGn.mean():.1%}; mean joint uncertainty kicker {np.nanmean(UNCK):.0f} mm, goalkeeper {np.nanmean(UNCG):.0f} mm | "
      f"hip yaw at contact, SAM 3D Body vs NLF: median |difference| {np.degrees(np.nanmedian(agree)):.1f} deg, "
      f"within 20 deg for {np.nanmean(agree < np.radians(20)):.1%} of the clips")
""")
cells.append(cat_md)
cat_src = cat_cell.source
for old, new in (('RUNS = (("G4", "one_foot", "q4_g4_probs.npz"),)', 'RUNS = (("N5", "one_foot", "q4_n5_probs.npz"),)'),
                 ("def fold(tr, te, mode):", "def fold(tr, te, mode, KC, GC):"),
                 ("for use_cols, basic, y, ok in ((KCOLS, KBASIC, ytk, QK[te]), (GCOLS, GBASIC, ytg, QG[te])):",
                  "for use_cols, basic, y, ok in ((KC, KBASIC, ytk, QK[te]), (GC, GBASIC, ytg, QG[te])):"),
                 ("for name, mode, fn in RUNS:\n", "for name, mode, fn in RUNS:\n    KC, GC = SETS[name]\n"),
                 ('RK, _ = ref_probs("q4_g3_probs.npz" if mode == "one_foot" else "q4_g3m_probs.npz")',
                  'RK, _ = ref_probs("q4_g4_probs.npz" if maybe("q4_g4_probs.npz") else "q4_g3_probs.npz")'),
                 ('_, RG = ref_probs("q4_g2_probs.npz" if mode == "one_foot" else "q4_g2m_probs.npz")',
                  '_, RG = ref_probs("q4_g4_probs.npz" if maybe("q4_g4_probs.npz") else "q4_g2_probs.npz")'),
                 ('rk = f"(G3 {', 'rk = f"(G4/G3 {'), ('rg = f"(G2 {', 'rg = f"(G4/G2 {'),
                 ("PK[va], PG[va] = fold(tr, va, mode)", "PK[va], PG[va] = fold(tr, va, mode, KC, GC)"),
                 ("PK[tq], PG[tq] = fold(trp, tq, mode)", "PK[tq], PG[tq] = fold(trp, tq, mode, KC, GC)"),
                 ('for tag, use_cols, y in (("kick", KCOLS, YKU), ("goalkeeper", GCOLS, YGU)):',
                  'for tag, use_cols, y in (("kick", KC, YKU), ("goalkeeper", GC, YGU)):'),
                 ('pre = "d3_" if tag == "kick" else "g3_"', 'pre = "n5_" if tag == "kick" else "n5g_"')):
    assert cat_src.count(old) == 1, old
    cat_src = cat_src.replace(old, new)
code(cat_src)
notebook(cells, "q4_last8_nlf.ipynb", gpu=False)
g5 = copy.deepcopy(cells)
for old, new in (('RUNS = (("N5", "one_foot", "q4_n5_probs.npz"),)', 'RUNS = (("G5", "one_foot", "q4_g5_probs.npz"),)'),):
    assert sum(c.source.count(old) for c in g5) == 1, old
    for c in g5:
        c.source = c.source.replace(old, new)
notebook(g5, "q4_last8_nlf2.ipynb", gpu=False)

# =============================================================================================== q4_j3d_lin
# Step 11i: linear models on the saved SAM 3D Body features (the sweep's best model was the linear one): stronger
# regularisation on the native five frames, the kicker's 40 ms grid, and the goalkeeper's grid. CPU, minutes.
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Q4 · Step 11i — linear models on SAM 3D Body's features

In step 11g a plain logistic regression on SAM 3D Body's features (the last frame and the mean over the five frames, standardised; C = 0.003) matched the GRUs. This notebook keeps that recipe and varies the input: **L3** / **L4** the native five frames with C = 0.001 / 0.0003; **LG** / **LG1** / **LG2** the kicker on the 40 ms grid of step 11f (C = 0.003 / 0.001 / 0.0003); **LK** / **LK1** / **LK2** the goalkeeper on his grid (canonical orientation, C = 0.003 / 0.001 / 0.0003). Same source-grouped folds as every other step. Inputs: the competition data, **q4_extract**, **q4_pose**, **q4_last5_j3d**, **q4_j3d_grid**. Then the same linear model on the second 3D body model's joints (NLF, step 11h): **LN** / **LN1** the kicker (C = 0.003 / 0.001), **LNK** the goalkeeper, and **LSN** on SAM 3D Body's and NLF's kicker features together. Extra input: **q4_nlf_grid**. Outputs: `q4_l*_probs.npz`, `q4_lg*_probs.npz`, `q4_lk*_probs.npz`, `q4_ln*_probs.npz`, `q4_lsn_probs.npz`. CPU, a few minutes.
""")
cells.append(nbf.v4.new_code_cell(setup_src))
code(r"""
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
z3 = np.load(find_one("q4_j3d_feats.npz"), allow_pickle=True)
o3 = pd.Series(np.arange(len(z3["clip"])), index=z3["clip"]).reindex(C["clip"]).values
X5, M5 = z3["x"][o3].astype(np.float32), z3["mask"][o3]
zg = np.load(find_one("q4_j3d_grid.npz"), allow_pickle=True)
og = pd.Series(np.arange(len(zg["clip"])), index=zg["clip"]).reindex(C["clip"]).values
XK, MK, XG, MG, KFLIP = (zg[k][og] for k in ("xk", "mk", "xg", "mg", "kflip"))
XK, XG = XK[:, ::-1].astype(np.float32), XG[:, ::-1].astype(np.float32)     # oldest -> newest, like X5
MK, MG = MK[:, ::-1].copy(), MG[:, ::-1].copy()
for M_ in (M5, MK, MG):
    M_[~M_.any(1)] = True                            # clips without the player keep an all-zero sequence
use = set(TODO)
print(f"native {X5.shape}, kicker grid {XK.shape} ({MK.mean():.1%} present), goalkeeper grid {XG.shape} ({MG.mean():.1%} present)")


def linear_fit_predict(X, M, tr, te, flipped, C_reg=0.003):
    # logistic regression on the last frame and the mean over the frames, standardised on the training fold;
    # flipped: clips whose features are in a mirrored orientation (labels mirrored for training, predictions mirrored back)
    m = M[..., None].astype(np.float32)
    pooled = lambda a, mm: np.concatenate([a[:, -1], (a * mm).sum(1) / np.maximum(mm.sum(1), 1)], 1)
    Ftr, Fte = pooled(X[tr], m[tr]), pooled(X[te], m[te])
    sc = StandardScaler().fit(Ftr)
    out = []
    for y in (yk, yg):
        yf = np.where(flipped, FLIP[np.clip(y, 0, 2)], y)
        model = LogisticRegression(C=C_reg, max_iter=3000).fit(sc.transform(Ftr), yf[tr].astype(int))
        p = np.zeros((len(te), 3))
        p[:, model.classes_.astype(int)] = model.predict_proba(sc.transform(Fte))
        out.append(p)
    pk, pg = out
    back = flipped[te]
    pk[back], pg[back] = pk[back][:, FLIP], pg[back][:, FLIP]
    return pk, pg


def run(name, X, M, fn, flipped, **kw):
    PK, PG = np.zeros((N, 3)), np.zeros((N, 3))
    trp, tq = np.array([i for i in P if i in use]), np.array([i for i in Q if i in use])
    t0, folds = time.time(), []
    for f, (tr, va) in enumerate(FOLDS):
        tr, va = np.array([i for i in tr if i in use]), np.array([i for i in va if i in use])
        if len(va) == 0 or len(tr) < 8:
            continue
        PK[va], PG[va] = linear_fit_predict(X, M, tr, va, flipped, **kw)
        folds.append((PK[va].argmax(1) == yk[va]).mean() if name[1] != "K" else (PG[va].argmax(1) == yg[va]).mean())
    PK[tq], PG[tq] = linear_fit_predict(X, M, trp, tq, flipped, **kw)
    ak, ag = (PK[trp].argmax(1) == yk[trp]).mean(), (PG[trp].argmax(1) == yg[trp]).mean()
    print(f"{name}: kick {ak:.4f}, keeper {ag:.4f} (folds {' '.join(f'{a:.3f}' for a in folds)}), {(time.time() - t0) / 60:.1f} min", flush=True)
    np.savez_compressed(f"{OUT}/{fn}", clip=C["clip"].values, kick=PK, keeper=PG)


run("L3", X5, M5, "q4_l3_probs.npz", UNI, C_reg=0.001)
run("LG", XK, MK, "q4_lg_probs.npz", UNI, C_reg=0.003)
run("LG1", XK, MK, "q4_lg1_probs.npz", UNI, C_reg=0.001)
run("LK", XG, MG, "q4_lk_probs.npz", KFLIP, C_reg=0.003)
run("LK1", XG, MG, "q4_lk1_probs.npz", KFLIP, C_reg=0.001)
run("L4", X5, M5, "q4_l4_probs.npz", UNI, C_reg=0.0003)             # even stronger regularisation
run("LG2", XK, MK, "q4_lg2_probs.npz", UNI, C_reg=0.0003)
run("LK2", XG, MG, "q4_lk2_probs.npz", KFLIP, C_reg=0.0003)

# the second 3D body model's features (step 11h, clip orientation): mirrored for the one-foot representation by
# negating x of the joints and swapping left/right joints; the pose parameters and 2D joints are dropped
zn = np.load(find_one("q4_nlf_grid.npz"), allow_pickle=True)
on = pd.Series(np.arange(len(zn["clip"])), index=zn["clip"]).reindex(C["clip"]).values
XKn, MKn, XGn, MGn = (zn[k][on] for k in ("xk", "mk", "xg", "mg"))
SWAP = np.arange(24)
for a, b in ((1, 2), (4, 5), (7, 8), (10, 11), (13, 14), (16, 17), (18, 19), (20, 21), (22, 23)):
    SWAP[a], SWAP[b] = b, a


def nlf_feats(x, m, flip):
    # (N, T, 288) -> (N, T, 168): the SMPL joints, the non-parametric joints (x negated and left/right swapped where
    # flip) and the 24 joint uncertainties; oldest -> newest
    k = x[..., :144].astype(np.float32).reshape(x.shape[:-1] + (2, 24, 3))
    kf = k[..., SWAP, :] * np.array([-1, 1, 1], np.float32)
    k = np.where(flip[:, None, None, None, None], kf, k)
    out = np.concatenate([k.reshape(x.shape[:-1] + (144,)), x[..., 216:240].astype(np.float32)], -1)[:, ::-1]
    return np.ascontiguousarray(out), np.ascontiguousarray(m[:, ::-1].copy())


XKn5, MKn5 = nlf_feats(XKn, MKn, UNI)
XGn5, MGn5 = nlf_feats(XGn, MGn, KFLIP)
for M_ in (MKn5, MGn5):
    M_[~M_.any(1)] = True
run("LN", XKn5, MKn5, "q4_ln_probs.npz", UNI, C_reg=0.003)           # NLF kicker grid
run("LN1", XKn5, MKn5, "q4_ln1_probs.npz", UNI, C_reg=0.001)
run("LNK", XGn5, MGn5, "q4_lnk_probs.npz", KFLIP, C_reg=0.003)       # NLF goalkeeper grid
both = np.concatenate([XK, XKn5], -1)                                  # SAM 3D Body + NLF, kicker grid
run("LSN", both, MK & MKn5 | (~MK & ~MKn5), "q4_lsn_probs.npz", UNI, C_reg=0.001)
""")
notebook(cells, "q4_j3d_lin.ipynb", gpu=False)

# =============================================================================================== q4_j3d_lin2
# Step 11j: more linear-model variants on SAM 3D Body's features — the last frame only, the last frame with mirror
# augmentation (the mirror-image estimate of step 11f with the mirrored label) + TTA, shrinkage LDA, elastic net. CPU.
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Q4 · Step 11j — linear-model variants on SAM 3D Body's features

The plain logistic regression of step 11i is the strongest kick model, so this notebook tries the cheap variations around it, all on the same folds: **L0** the last frame only (C = 0.001); **L0m** the last frame with **mirror augmentation** — step 11f also ran SAM 3D Body on the mirror image of the last frame, which is a second training example with the mirrored label, and at test time the two orientations are averaged; **LDA** shrinkage linear discriminant analysis on the last frame + mean features; **LEN** an elastic-net logistic regression (feature selection) on the same. Inputs: the competition data, **q4_extract**, **q4_pose**, **q4_last5_j3d**, **q4_j3d_grid**. Outputs: `q4_l0_probs.npz`, `q4_l0m_probs.npz`, `q4_lda_probs.npz`, `q4_len_probs.npz`. CPU, about 10 minutes.
""")
cells.append(nbf.v4.new_code_cell(setup_src))
code(r"""
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
z3 = np.load(find_one("q4_j3d_feats.npz"), allow_pickle=True)
o3 = pd.Series(np.arange(len(z3["clip"])), index=z3["clip"]).reindex(C["clip"]).values
X5, M5 = z3["x"][o3].astype(np.float32), z3["mask"][o3]
M5 &= ~(X5 == 0).all(2)
zg = np.load(find_one("q4_j3d_grid.npz"), allow_pickle=True)
og = pd.Series(np.arange(len(zg["clip"])), index=zg["clip"]).reindex(C["clip"]).values
XK, MK, XM0, MM0 = (zg[k][og] for k in ("xk", "mk", "xm0", "mm0"))
X0, M0 = XK[:, 0].astype(np.float32), MK[:, 0].copy()                 # the last frame, one-foot orientation
XM0 = XM0.astype(np.float32)                                           # its mirror image (the other foot), same clips
use = set(TODO)
print(f"native {X5.shape} ({M5.mean():.1%} present), last frame {X0.shape} ({M0.mean():.1%}), mirror image {MM0.mean():.1%}")


def pooled(X, M):
    m = M[..., None].astype(np.float32)
    return np.concatenate([X[:, -1], (X * m).sum(1) / np.maximum(m.sum(1), 1)], 1)


def fit3(model, Ftr, ytr, Fte):
    model.fit(Ftr, ytr.astype(int))
    p = np.zeros((len(Fte), 3))
    p[:, model.classes_.astype(int)] = model.predict_proba(Fte)
    return p


def linear(F, tr, te, make):
    # F: (N, d) features in the one-foot orientation; predictions returned in the clip's own orientation
    sc = StandardScaler().fit(F[tr])
    pk, pg = (fit3(make(), sc.transform(F[tr]), y[tr], sc.transform(F[te])) for y in (YKU, YGU))
    back = UNI[te]
    pk[back], pg[back] = pk[back][:, FLIP], pg[back][:, FLIP]
    return pk, pg


def linear_mirror(F, Fm, ok, tr, te, make):
    # mirror augmentation: the mirror-image features with the mirrored label join the training set; at test time the two
    # orientations are averaged (the mirror-image prediction mirrored back)
    trm = tr[ok[tr]]
    Ftr = np.concatenate([F[tr], Fm[trm]])
    sc = StandardScaler().fit(Ftr)
    out = []
    for y in (YKU, YGU):
        ytr = np.r_[y[tr], FLIP[np.clip(y[trm], 0, 2)]]
        model = make()
        model.fit(sc.transform(Ftr), ytr.astype(int))
        p = np.zeros((len(te), 3))
        p[:, model.classes_.astype(int)] = model.predict_proba(sc.transform(F[te]))
        q = np.zeros((len(te), 3))
        q[:, model.classes_.astype(int)] = model.predict_proba(sc.transform(Fm[te]))
        q = q[:, FLIP]
        w = ok[te][:, None]
        out.append(np.where(w, (p + q) / 2, p))
    pk, pg = out
    back = UNI[te]
    pk[back], pg[back] = pk[back][:, FLIP], pg[back][:, FLIP]
    return pk, pg


def run(name, fn, fp):
    PK, PG = np.zeros((N, 3)), np.zeros((N, 3))
    trp, tq = np.array([i for i in P if i in use]), np.array([i for i in Q if i in use])
    t0, folds = time.time(), []
    for f, (tr, va) in enumerate(FOLDS):
        tr, va = np.array([i for i in tr if i in use]), np.array([i for i in va if i in use])
        if len(va) == 0 or len(tr) < 8:
            continue
        PK[va], PG[va] = fp(tr, va)
        folds.append((PK[va].argmax(1) == yk[va]).mean())
    PK[tq], PG[tq] = fp(trp, tq)
    ak, ag = (PK[trp].argmax(1) == yk[trp]).mean(), (PG[trp].argmax(1) == yg[trp]).mean()
    print(f"{name}: kick {ak:.4f} (folds {' '.join(f'{a:.3f}' for a in folds)}), keeper {ag:.4f}, {(time.time() - t0) / 60:.1f} min", flush=True)
    np.savez_compressed(f"{OUT}/{fn}", clip=C["clip"].values, kick=PK, keeper=PG)


LR = lambda c: (lambda: LogisticRegression(C=c, max_iter=3000))
F5 = pooled(X5, M5)
run("L0", "q4_l0_probs.npz", lambda tr, te: linear(X0, tr, te, LR(0.001)))
run("L0m", "q4_l0m_probs.npz", lambda tr, te: linear_mirror(X0, XM0, MM0 & M0, tr, te, LR(0.001)))
run("L0m3", "q4_l0m3_probs.npz", lambda tr, te: linear_mirror(X0, XM0, MM0 & M0, tr, te, LR(0.003)))
run("LDA", "q4_lda_probs.npz", lambda tr, te: linear(F5, tr, te, lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")))
run("LEN", "q4_len_probs.npz", lambda tr, te: linear(F5, tr, te, lambda: LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=0.01, max_iter=2000, tol=1e-3)))
""")
notebook(cells, "q4_j3d_lin2.ipynb", gpu=False)

# =============================================================================================== q4_ball_axis
# Step 12: two new information sources. (a) The ball in the last four frames: is it already moving (contact inside the
# clip) and where to? (b) SAM 3D Body's camera translation of both players in the last frame -> the direction of the
# goal in 3D, so that hip/shoulder yaw can be measured against the real goal direction instead of the image axis.
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Q4 · Step 12 — the ball in the last frames, and the goal direction in 3D

Every kick model so far reads the same cue, the kicker's body at contact, so adding models only averages noise. Two things the pipeline has never measured:

1. **The ball.** The clips end 0.02 s before the *annotated* contact; a frame or two of annotation error leaves the ball already on its way in some clips. This notebook detects the ball (YOLO, COCO class 32) in the last four frames at 1920 px, follows it backwards from the kicker's feet, removes the camera motion with the step-10b homographies, and measures its displacement along and across the kicker → goalkeeper axis. The diagnostic below says in how many public clips the ball is clearly moving and how well the direction of that movement agrees with the label; the features (`q4_ball_feats.npz`) and a CatBoost on them alone (**Ball**) are saved either way.
2. **The goal direction in 3D.** Step 10c measured the hips' yaw against the image x axis; the camera sits 30–45° behind the kicker, differently in every source, which adds a source-dependent error to the strongest feature. SAM 3D Body also outputs each person's camera translation: with both players' translations the kicker → goalkeeper vector is known in 3D (`q4_axis.npz`), and step 10f recomputes the geometry against it.

Inputs: the competition data, **q4_extract**, **q4_pose**, **q4_last8** (`q4_last8_pose.npz`), **q4_last5_j3d** (unused, inherited); the Kaggle secret `HF_TOKEN` for part 2. GPU, about 35 minutes.
""")
cells.append(nbf.v4.new_code_cell(setup_src))
cells.append(nbf.v4.new_code_cell(frames_src))

md(r"""
## 1. The ball in the last four frames
""")
code(r"""
import threading, queue
try:
    from ultralytics import YOLO
except ModuleNotFoundError:
    pip("ultralytics")
    from ultralytics import YOLO
z8 = np.load(find_one("q4_last8_pose.npz"), allow_pickle=True)
o8 = pd.Series(np.arange(len(z8["clip"])), index=z8["clip"]).reindex(C["clip"]).values
KP8, B8, H8, BEF8 = z8["kp5"][o8], z8["b5"][o8], z8["h5"][o8], z8["before"][o8]
NL8, NB = KP8.shape[2], 4                            # step 10b kept the last eight frames; the ball is looked for in the last four
NL = NB                                              # read_last keeps the last NL frames
for DET_W in ("yolo26x.pt", "yolo11x.pt"):
    try:
        YOLO(DET_W)
        break
    except Exception as e:
        print(f"{DET_W} unavailable ({type(e).__name__})")
NGPU = max(torch.cuda.device_count(), 1)
DETS = []
for g in range(NGPU):
    det = YOLO(DET_W)
    kw = dict(imgsz=1920, conf=0.03, iou=0.5, classes=[32], max_det=12, verbose=False, device=g if DEVICE == "cuda" else "cpu")
    if DEVICE == "cuda":
        try:
            det.predict(np.zeros((320, 320, 3), np.uint8), quantize=16, **kw)
            kw["quantize"] = 16
        except Exception:
            kw["half"] = True
    DETS.append((det, kw))


def warp(pts, Hm):                                   # (..., 2) pixel points through a homography
    p = np.concatenate([pts, np.ones(pts.shape[:-1] + (1,))], -1) @ Hm.T
    return p[..., :2] / p[..., 2:3]


def feet_of(i, t8):
    # the kicker's reference point in frame t8 of the last eight: the ankle midpoint when RTMW saw it, else the box bottom
    kp, b = KP8[i, 0, t8], B8[i, 0, t8]
    if kp[[15, 16], 2].min() > 0.3:
        return kp[[15, 16], :2].astype(np.float64).mean(0)
    if np.isfinite(b[0]):
        return np.array([(b[0] + b[2]) / 2, b[3]], np.float64)
    return None


def ball_track(i, frames, g):
    # the ball nearest the kicker's feet in the last frame, followed backwards frame by frame; positions in the last
    # frame's coordinates (camera motion removed). (NB, 5): x, y, confidence, radius in px, distance to the feet in heights
    det, kw = DETS[g]
    res = det.predict(frames, **kw)
    hk = float(B8[i, 0, -1, 3] - B8[i, 0, -1, 1]) if np.isfinite(B8[i, 0, -1, 0]) else np.nan
    hk = hk if np.isfinite(hk) and hk > 8 else 80.0
    out, prev = np.full((NB, 5), np.nan, np.float32), None
    for k in range(NB - 1, -1, -1):                  # newest first
        t8, r = NL8 - NB + k, res[k]
        if r.boxes is None or len(r.boxes) == 0:
            prev = None
            continue
        xyxy, conf = r.boxes.xyxy.cpu().numpy().astype(np.float64), r.boxes.conf.cpu().numpy().astype(np.float64)
        cen = np.c_[(xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2]
        rad = (xyxy[:, 2] - xyxy[:, 0] + xyxy[:, 3] - xyxy[:, 1]) / 4
        ref = feet_of(i, t8)
        Hm = H8[i, t8].astype(np.float64)
        if prev is not None:                         # the ball of the later frame, brought back into this frame
            d = np.linalg.norm(cen - warp(prev, np.linalg.inv(Hm)), axis=1) / hk
            cand, score = d < 1.5, d
        elif ref is not None:
            d = np.linalg.norm(cen - ref, axis=1) / hk
            cand, score = d < 2.5, d - 0.5 * conf
        else:
            cand, score = np.ones(len(cen), bool), -conf
        if not cand.any():
            prev = None
            continue
        j = int(np.argmin(np.where(cand, score, np.inf)))
        stab = warp(cen[j], Hm)
        out[k] = [stab[0], stab[1], conf[j], rad[j], np.linalg.norm(cen[j] - ref) / hk if ref is not None else np.nan]
        prev = stab
    return out, hk


def ball_feats(i, trk, hk):
    # in the last frame's coordinates, in kicker heights; "along" = towards the goalkeeper, "perp" > 0 = the kicker's right
    f = {}
    ref0, gk = feet_of(i, NL8 - 1), B8[i, 1, -1]
    axis = None
    if ref0 is not None and np.isfinite(gk[0]):
        v = np.array([(gk[0] + gk[2]) / 2, gk[3]]) - ref0
        if np.linalg.norm(v) > 1:
            axis = v / np.linalg.norm(v)
    perp = np.array([-axis[1], axis[0]]) if axis is not None else None
    found = np.isfinite(trk[:, 0])
    f["ball_found_t0"], f["ball_found_n"] = float(found[-1]), float(found.sum())
    f["ball_conf_t0"], f["ball_rad_t0"], f["ball_dist_t0"] = trk[-1, 2], trk[-1, 3] / hk, trk[-1, 4]
    pos, bef = trk[:, :2].astype(np.float64), BEF8[i, NL8 - NB:]
    if ref0 is not None and found[-1]:
        rel = (pos[-1] - ref0) / hk
        f["ball_dx_t0"], f["ball_dy_t0"] = rel
        if axis is not None:
            f["ball_along_t0"], f["ball_perp_t0"] = rel @ axis, rel @ perp
    for name, k0 in (("v1", NB - 2), ("v3", 0)):     # over the last step and over the last three steps
        if found[-1] and found[k0]:
            dt = max(float(bef[k0] - bef[-1]), 1e-3)
            v = (pos[-1] - pos[k0]) / hk / dt
            f[f"ball_{name}_x"], f[f"ball_{name}_y"], f[f"ball_{name}_speed"] = v[0], v[1], np.linalg.norm(v)
            if axis is not None:
                f[f"ball_{name}_along"], f[f"ball_{name}_perp"] = v @ axis, v @ perp
    f["ball_axis_x"], f["ball_axis_y"] = (axis[0], axis[1]) if axis is not None else (np.nan, np.nan)
    return f


TRK, HK = np.full((N, NB, 5), np.nan, np.float32), np.full(N, np.nan, np.float32)
DONE, FAIL = np.zeros(N, bool), [0] * NGPU


def frames4(i):
    try:
        frames, fps = read_last(PATHS[i], float(C["fps"].iloc[i]))
    except Exception:
        frames = None
    return i, frames


def prefetch(items, depth=3):
    q = queue.Queue(depth)

    def run():
        for i in items:
            try:
                q.put(frames4(i))
            except Exception:
                q.put((i, None))
        q.put(None)

    threading.Thread(target=run, daemon=True).start()
    while (x := q.get()) is not None:
        yield x


def worker(g, clips):
    for n, (i, frames) in enumerate(prefetch(clips)):
        if frames is not None:
            try:
                TRK[i], HK[i] = ball_track(i, frames, g)
            except Exception as e:
                FAIL[g] += 1
                if FAIL[g] <= 3:
                    print(f"GPU {g}: clip {i} failed: {repr(e)[-400:]}", flush=True)
        DONE[i] = True
        if g == 0 and (n + 1) % 100 == 0:
            print(f"ball: {int(DONE.sum())}/{len(TODO)} clips, {(time.time() - t0) / 60:.1f} min, {sum(FAIL)} failed", flush=True)


t0 = time.time()
threads = [threading.Thread(target=worker, args=(g, TODO[g::NGPU])) for g in range(NGPU)]
for th in threads:
    th.start()
for th in threads:
    th.join()
left = [i for i in TODO if not DONE[i]]
if left:
    worker(0, left)
done = np.array(TODO)
FB = pd.DataFrame([ball_feats(i, TRK[i], HK[i] if np.isfinite(HK[i]) else 80.0) for i in range(N)]).astype(np.float32)
for c in ["ball_dx_t0", "ball_dy_t0", "ball_along_t0", "ball_perp_t0"] + [f"ball_{n}_{k}" for n in ("v1", "v3") for k in ("x", "y", "speed", "along", "perp")]:
    if c not in FB:
        FB[c] = np.nan
np.savez_compressed(f"{OUT}/q4_ball_feats.npz", clip=C["clip"].values, track=TRK, hk=HK, cols=np.array(FB.columns), feats=FB.values)
print(f"ball: {len(TODO)} clips in {(time.time() - t0) / 60:.1f} min, {sum(FAIL)} failed | ball found in the last frame "
      f"{FB['ball_found_t0'][done].mean():.1%}, in all four {np.mean(FB['ball_found_n'][done] == NB):.1%} | distance to the "
      f"feet in the last frame: median {np.nanmedian(FB['ball_dist_t0'][done]):.2f} heights", flush=True)

# the diagnostic: is the ball already moving at the end, and does its direction give the kick away?
pubd = np.array([i for i in done if pub[i]])
sp = FB["ball_v1_speed"].values[pubd]
print("last-step ball speed (heights per second) among public clips with the ball in the last two frames:",
      {q: round(float(np.nanpercentile(sp, q)), 1) for q in (50, 75, 90, 95, 99)})
lr = pubd[np.isin(yk[pubd], [0, 2])]
for thr in (3, 5, 8, 12, 20):
    m = lr[np.nan_to_num(FB["ball_v1_speed"].values[lr]) > thr]
    if len(m):
        guess = np.where(FB["ball_v1_perp"].values[m] > 0, 2, 0)
        print(f"  speed > {thr:2d}: {len(m):4d} left/right clips ({len(m) / len(lr):.1%}); sign of the across-axis velocity "
              f"= kick side in {np.mean(guess == yk[m]):.1%}", flush=True)
""")

md(r"""
## 2. A CatBoost on the ball features alone (kick branch; goalkeeper copied from G2)
""")
code(r"""
from catboost import CatBoostClassifier
CBB = dict(iterations=600, learning_rate=0.03, depth=4, l2_leaf_reg=5, loss_function="MultiClass", verbose=0, thread_count=4,
           allow_writing_files=False)
X = FB.copy()
X["foot"], X["side"] = foot, np.where(np.isfinite(FB["ball_axis_x"]), np.sign(FB["ball_axis_x"]), 0.0)
UNI = foot < 0
XU = X.copy()
flip_cols = [c for c in X.columns if c.endswith(("_perp", "_perp_t0", "_x", "_dx_t0"))] + ["side"]
XU.loc[UNI, flip_cols] = -XU.loc[UNI, flip_cols]   # one kicking foot: mirror every left/right quantity
XU.loc[UNI, "foot"] = 1.0
YKU = np.where(UNI, FLIP[np.clip(yk, 0, 2)], yk)


def fit_predict(tr, te):
    p = np.zeros((len(te), 3))
    for s in (0, 1, 2):
        m = CatBoostClassifier(random_seed=s, **CBB).fit(XU.iloc[tr], YKU[tr].astype(int))
        q = np.zeros((len(te), 3))
        q[:, np.asarray(m.classes_).astype(int)] = m.predict_proba(XU.iloc[te])
        p += q / 3
    back = UNI[te]
    p[back] = p[back][:, FLIP]
    return p


zg = np.load(find_one("q4_g2_probs.npz"), allow_pickle=True)
og = pd.Series(np.arange(len(zg["clip"])), index=zg["clip"]).reindex(C["clip"]).values
PG = zg["keeper"][og]
PK = np.zeros((N, 3))
use = set(TODO)
trp, tq = np.array([i for i in P if i in use]), np.array([i for i in Q if i in use])
for f, (tr, va) in enumerate(FOLDS):
    tr, va = np.array([i for i in tr if i in use]), np.array([i for i in va if i in use])
    if len(va) and len(tr) >= 8:
        PK[va] = fit_predict(tr, va)
        print(f"Ball fold {f + 1}: kick {(PK[va].argmax(1) == yk[va]).mean():.3f}", flush=True)
PK[tq] = fit_predict(trp, tq)
print(f"Ball out-of-fold: kick {(PK[trp].argmax(1) == yk[trp]).mean():.4f} on {len(trp)} clips")
np.savez_compressed(f"{OUT}/q4_ball_probs.npz", clip=C["clip"].values, kick=PK, keeper=PG)
m = CatBoostClassifier(random_seed=0, **CBB).fit(XU.iloc[trp], YKU[trp].astype(int))
print("top features:", ", ".join(f"{k} {v:.1f}" for k, v in pd.Series(m.get_feature_importance(), index=XU.columns).sort_values(ascending=False).head(12).items()))
""")

md(r"""
## 3. Both players' camera translation in the last frame (SAM 3D Body) → the goal direction in 3D
""")
indent = lambda s: "\n".join(("    " + l) if l.strip() else l for l in s.splitlines())
load_guarded = load_src.replace(
    'if not HF_TOKEN:\n    raise RuntimeError("no HF_TOKEN secret attached (Add-ons > Secrets): the SAM 3D Body weights are gated")\n', "")
assert load_guarded != load_src
cells.append(nbf.v4.new_code_cell("AXIS_OK = bool(HF_TOKEN)                         # part 3 needs the gated weights\n"
                                  "if not AXIS_OK:\n    print('no HF_TOKEN secret attached: part 3 (goal direction in 3D) is skipped', flush=True)\n"
                                  "if AXIS_OK:\n" + indent(load_guarded)))
axis_src = r"""
NL = 1                                               # read_last keeps the last frame only
AXT = np.full((N, 2, 3), np.nan, np.float32)         # camera translation (x right, y down, z depth; metres) of kicker, goalkeeper
AXK = np.full((N, 2, 70, 3), np.nan, np.float32)     # their 3D keypoints, uncentred, camera coordinates
AXR = np.full((N, 2, 3), np.nan, np.float32)         # global rotation
DONE, FAIL = np.zeros(N, bool), [0] * NGPU


def last_frame(i):
    try:
        frames, fps = read_last(PATHS[i], float(C["fps"].iloc[i]))
    except Exception:
        frames = None
    if frames is None:
        return i, None, None
    return i, cv2.cvtColor(frames[-1], cv2.COLOR_BGR2RGB), boxes_at(i, [0.0])[:, 0]


def prefetch2(items, depth=3):
    q = queue.Queue(depth)

    def run():
        for i in items:
            try:
                q.put(last_frame(i))
            except Exception:
                q.put((i, None, None))
        q.put(None)

    threading.Thread(target=run, daemon=True).start()
    while (x := q.get()) is not None:
        yield x


def axis_worker(g, clips):
    torch.cuda.set_device(g)
    for n, (i, im, B) in enumerate(prefetch2(clips)):
        if im is not None:
            for p in range(2):
                if np.isfinite(B[p, 0]):
                    try:
                        o = ESTS[g].process_one_image(im, bboxes=np.asarray(B[p], np.float32)[None], inference_type="body")[0]
                        AXT[i, p] = np.asarray(o["pred_cam_t"], np.float32).ravel()[:3]
                        AXK[i, p] = np.asarray(o["pred_keypoints_3d"], np.float32).reshape(-1, 3)
                        AXR[i, p] = np.asarray(o["global_rot"], np.float32).ravel()[:3]
                    except Exception as e:
                        FAIL[g] += 1
                        if FAIL[g] <= 3:
                            print(f"GPU {g}: clip {i} player {p} failed: {repr(e)[-400:]}", flush=True)
        DONE[i] = True
        if g == 0 and (n + 1) % 100 == 0:
            print(f"axis: {int(DONE.sum())}/{len(TODO)} clips, {(time.time() - t0) / 60:.1f} min, {sum(FAIL)} failed", flush=True)


for g in range(NGPU):                                # fp16 as in step 11c (it matched fp32 there)
    m = ESTS[g].model
    m._set_fp16(m.backbone, torch.float16)
    m.backbone_dtype = torch.float16
t0 = time.time()
threads = [threading.Thread(target=axis_worker, args=(g, TODO[g::NGPU])) for g in range(NGPU)]
for th in threads:
    th.start()
for th in threads:
    th.join()
left = [i for i in TODO if not DONE[i]]
if left:
    axis_worker(0, left)
np.savez_compressed(f"{OUT}/q4_axis.npz", clip=C["clip"].values, cam_t=AXT, kp=AXK, grot=AXR)
ok = np.isfinite(AXT[done, 0, 0]) & np.isfinite(AXT[done, 1, 0])
d = AXT[done, 1] - AXT[done, 0]
az = np.degrees(np.arctan2(d[:, 2], d[:, 0]))         # azimuth of the kicker -> goalkeeper direction: 0 = image right, +-180 = image left
dist = np.linalg.norm(d, axis=1)
azf = np.where(az > 90, az - 180, np.where(az < -90, az + 180, az))        # folded onto the image axis: 0 = side-on
print(f"axis: {len(TODO)} clips in {(time.time() - t0) / 60:.1f} min, {sum(FAIL)} failed | both players in 3D: {ok.mean():.1%} | "
      f"kicker -> goalkeeper distance: median {np.nanmedian(dist[ok]):.1f} m (10-90%: {np.nanpercentile(dist[ok], 10):.1f}-"
      f"{np.nanpercentile(dist[ok], 90):.1f}) | |azimuth| from the image axis: median {np.nanmedian(np.abs(azf[ok])):.0f} deg, "
      f"10-90%: {np.nanpercentile(np.abs(azf[ok]), 10):.0f}-{np.nanpercentile(np.abs(azf[ok]), 90):.0f} | "
      f"kicker depth: median {np.nanmedian(AXT[done, 0, 2]):.1f} m", flush=True)
"""
code("if AXIS_OK:\n" + indent(axis_src.strip()))
notebook(cells, "q4_ball_axis.ipynb", gpu=True)

# =============================================================================================== q4_last8_axis
# Step 10f: G4 with the goal direction taken from 3D (step 12's q4_axis.npz) instead of the image axis — every 3D body is
# rotated about the vertical so that the kicker -> goalkeeper vector is +x; hip/shoulder yaw then measure the real
# goal direction. G6 (one kicking foot) and G6m (mirror augmentation), CPU, one notebook each.
cells = copy.deepcopy(g4)
cells[0].source = cells[0].source.replace("# Q4 · Step 10d — G4: 3D geometry on a fixed-time grid, for the kicker and the goalkeeper + CatBoost",
                                          "# Q4 · Step 10f — G6: G4 with the goal direction measured in 3D") + r"""

**This notebook (step 10f):** step 12 ran SAM 3D Body on both players in the last frame and kept their camera translations; the kicker → goalkeeper vector gives the direction of the goal in the camera's 3D frame, with an azimuth that differs from the image axis by whatever angle the camera sits at (30–45° behind the kicker in most broadcasts, differently in every source). Here every 3D body — the kicker's grid and the goalkeeper's — is rotated about the vertical so that this vector is +x before the geometry is computed, instead of the image-axis flip of step 10c/10d; the azimuth, the players' 3D distance and the kicker's depth are added as features. Everything else is G4. Extra input: **q4_ball_axis** (`q4_axis.npz`). Outputs: `q4_g6_probs.npz` or `q4_g6m_probs.npz`.
"""
# 1. the loader: the goal axis
src1 = next(c for c in cells if "q4_j3d_grid.npz" in c.source and "zg = np.load" in c.source)
src1.source += r"""

za = np.load(find_one("q4_axis.npz"), allow_pickle=True)
oa = pd.Series(np.arange(len(za["clip"])), index=za["clip"]).reindex(C["clip"]).values
CAMT = za["cam_t"][oa].astype(np.float64)            # (N, 2, 3): kicker, goalkeeper translations (x right, y down, z depth)
DAX = CAMT[:, 1] - CAMT[:, 0]
AZ = np.arctan2(DAX[:, 2], DAX[:, 0])                # azimuth of the goal direction: 0 = image right, +-pi = image left
AX_OK = np.isfinite(AZ)
AX_DIST, AX_DEPTH = np.linalg.norm(DAX, axis=1), CAMT[:, 0, 2]
print(f"goal axis from 3D for {AX_OK.mean():.1%} of the clips; kicker -> goalkeeper distance median {np.nanmedian(AX_DIST):.1f} m; "
      f"|azimuth| folded onto the image axis: median {np.degrees(np.nanmedian(np.abs(np.where(np.abs(AZ) > np.pi / 2, np.pi - np.abs(AZ), np.abs(AZ))))):.0f} deg")


def rot_goal(K, phi):
    # rotate (…, 3) camera-frame points about the vertical so that the direction of azimuth phi becomes +x
    c, s = np.cos(phi), np.sin(phi)
    x, z = K[..., 0] * c + K[..., 2] * s, -K[..., 0] * s + K[..., 2] * c
    return np.stack([x, K[..., 1], z], -1)
"""
# 2. the kicker's geometry: rotation instead of the image-axis flip
src2 = next(c for c in cells if "def kicker_frames(i):" in c.source)
old = "    K = K * [SIDE[i] * sgn, 1, 1]                    # the goal at +x\n    per = [one(K[t], ef) for t in range(NK3)]"
new = ("    phi = AZ[i] if AX_OK[i] else (0.0 if SIDE[i] > 0 else np.pi)        # the goal direction in 3D, else the image axis\n"
       "    if mirror:\n        phi = np.pi - phi                            # a mirror image reverses the azimuth\n"
       "    K = rot_goal(K, phi)                             # the goal at +x, measured in 3D\n"
       "    per = [one(K[t], ef) for t in range(NK3)]")
assert src2.source.count(old) == 1
src2.source = src2.source.replace(old, new)
old = '    f["d3_fps"] = FPS[i]\n    return f\n'
new = ('    f["d3_fps"] = FPS[i]\n    f["ax_phi"] = abs(np.pi - abs(phi)) if abs(phi) > np.pi / 2 else abs(phi)    # camera angle off side-on\n'
       '    f["ax_dist"], f["ax_depth"], f["ax_ok"] = AX_DIST[i], AX_DEPTH[i], float(AX_OK[i])\n    return f\n')
assert src2.source.count(old) == 1
src2.source = src2.source.replace(old, new)
# 3. the goalkeeper's geometry: same rotation (the kicker then sits at -x)
src3 = next(c for c in cells if "def featsg(i, mirror=False):" in c.source)
old = "    K = K * [SIDE[i] * sgn, 1, 1]                    # the kicker at -x\n    per = [oneg(K[t]) for t in range(NG3)]"
new = ("    phi = AZ[i] if AX_OK[i] else (0.0 if SIDE[i] > 0 else np.pi)\n"
       "    if mirror:\n        phi = np.pi - phi\n"
       "    K = rot_goal(K, phi)                             # the kicker at -x, measured in 3D\n"
       "    per = [oneg(K[t]) for t in range(NG3)]")
assert src3.source.count(old) == 1
src3.source = src3.source.replace(old, new)
# 4. the runs
src4 = next(c for c in cells if 'RUNS = (("G4", "one_foot", "q4_g4_probs.npz"),)' in c.source)
for old, new in (('RUNS = (("G4", "one_foot", "q4_g4_probs.npz"),)', 'RUNS = (("G6", "one_foot", "q4_g6_probs.npz"),)'),
                 ('RK, _ = ref_probs("q4_g3_probs.npz" if mode == "one_foot" else "q4_g3m_probs.npz")',
                  'RK, _ = ref_probs("q4_g4_probs.npz" if mode == "one_foot" else "q4_g4m_probs.npz")'),
                 ('_, RG = ref_probs("q4_g2_probs.npz" if mode == "one_foot" else "q4_g2m_probs.npz")',
                  '_, RG = ref_probs("q4_g4_probs.npz" if mode == "one_foot" else "q4_g4m_probs.npz")'),
                 ('rk = f"(G3 {', 'rk = f"(G4 {'), ('rg = f"(G2 {', 'rg = f"(G4 {')):
    assert src4.source.count(old) == 1, old
    src4.source = src4.source.replace(old, new)
notebook(cells, "q4_last8_axis.ipynb", gpu=False)
g6m = copy.deepcopy(cells)
for old, new in (('RUNS = (("G6", "one_foot", "q4_g6_probs.npz"),)', 'RUNS = (("G6m", "mirror", "q4_g6m_probs.npz"),)'),
                 ("# Q4 · Step 10f — G6:", "# Q4 · Step 10f (mirror augmentation) — G6m:")):
    assert sum(c.source.count(old) for c in g6m) == 1, old
    for c in g6m:
        c.source = c.source.replace(old, new)
notebook(g6m, "q4_last8_axism.ipynb", gpu=False)

# =============================================================================================== q4_last8_src
# Step 10g: G6 with every feature also given RELATIVE TO ITS SOURCE VIDEO (label-free, transductive). The clips of one source
# share the camera, the goalkeeper and often the kickers; the private sources (8-16 clips each) are unseen in training, so each
# feature is centred on the mean over its own source's clips, public and private alike. G7 (one kicking foot, raw + centred),
# G7m (mirror augmentation) and G7c (centred features only). CPU, one notebook each.
g6 = copy.deepcopy(cells)
cells = copy.deepcopy(g6)
cells[0].source = cells[0].source.replace("# Q4 · Step 10f — G6: G4 with the goal direction measured in 3D",
                                          "# Q4 · Step 10g — G7: G6 with every feature relative to its source video") + r"""

**This notebook (step 10g):** the clips of one `source_id` share the camera, the goalkeeper and often the kickers, and almost every private source is unseen in training. Every feature (2D and 3D, kicker and goalkeeper) is therefore also given **relative to the mean over its source's clips** — public and private alike, labels never used — so the model compares a kicker's hips, foot and run-up with the other kicks of the same shootout rather than with an absolute scale that depends on the camera. The source mean is shrunk towards the global mean by n / (n + 3) and yaw angles use the circular mean; the raw features stay alongside (G7, G7m) or are dropped (G7c). Everything else is G6. Outputs: `q4_g7_probs.npz`, `q4_g7m_probs.npz` or `q4_g7c_probs.npz`.
"""
i3 = next(k for k, c in enumerate(cells) if c.source.startswith("## 3. CatBoost"))
cells.insert(i3, nbf.v4.new_markdown_cell("## 2d. Every feature relative to its own source video"))
cells.insert(i3 + 1, nbf.v4.new_code_cell(r"""
CENTER_MODE = "both"                                 # "both": raw + centred features; "only": centred (+ the global ones)
CSHRINK = 3.0                                        # the source mean is shrunk towards the global mean by n / (n + CSHRINK)
SRC = C["source_id"].values
NOCENTER = {"foot", "side", "d3_fps", "ax_phi", "ax_dist", "ax_depth", "ax_ok"}
wrap_pi = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def centred(F):
    # F: one orientation's features. Returns the same columns (prefixed c_) minus the shrunk per-source mean; the mean of a yaw
    # or twist column is circular. Only the clips' own source is used: the private clips are centred on their own sources.
    cols = [c for c in F.columns if c not in NOCENTER]
    V = F[cols].values.astype(np.float64)
    ang = np.array([("yaw" in c or "twist" in c) for c in cols])
    fin = np.isfinite(V)
    V0, S0, C0 = np.where(fin, V, 0.0), np.where(fin, np.sin(V), 0.0), np.where(fin, np.cos(V), 0.0)

    def mean_of(rows):
        n = fin[rows].sum(0)
        mu = V0[rows].sum(0) / np.maximum(n, 1)
        mu[ang] = np.arctan2(S0[rows].sum(0), C0[rows].sum(0))[ang]
        return mu, n

    mug, _ = mean_of(np.arange(len(F)))
    out = np.full_like(V, np.nan)
    for s in np.unique(SRC):
        rows = np.where(SRC == s)[0]
        mus, n = mean_of(rows)
        w = n / (n + CSHRINK)
        mu = np.where(ang, wrap_pi(mug + w * wrap_pi(mus - mug)), (1 - w) * mug + w * mus)
        d = V[rows] - mu
        d[:, ang] = wrap_pi(d[:, ang])
        out[rows] = d
    return pd.DataFrame(out.astype(np.float32), columns=[f"c_{c}" for c in cols], index=F.index)


t0 = time.time()
CX, CM = centred(FX), centred(FM)
CU = pd.DataFrame(np.where(UNI[:, None], CM.values, CX.values), columns=CX.columns)
FX, FM, FU = pd.concat([FX, CX], axis=1), pd.concat([FM, CM], axis=1), pd.concat([FU, CU], axis=1)
cen = lambda cols: [f"c_{c}" for c in cols if c not in NOCENTER]
if CENTER_MODE == "both":
    KCOLS, GCOLS = KCOLS + cen(KCOLS), GCOLS + cen(GCOLS)
elif CENTER_MODE == "only":
    KCOLS, GCOLS = [c for c in KCOLS if c in NOCENTER] + cen(KCOLS), [c for c in GCOLS if c in NOCENTER] + cen(GCOLS)
n_src = pd.Series(SRC).value_counts()
print(f"{CX.shape[1]} centred features in {time.time() - t0:.0f} s ({CENTER_MODE}) -> kick features {len(KCOLS)}, goalkeeper "
      f"features {len(GCOLS)}; clips per source: median {n_src.median():.0f}, min {n_src.min()}, "
      f"{int((n_src <= 2).sum())} sources with <= 2 clips")
""".strip()))
src4 = next(c for c in cells if 'RUNS = (("G6", "one_foot", "q4_g6_probs.npz"),)' in c.source)
for old, new in (('RUNS = (("G6", "one_foot", "q4_g6_probs.npz"),)', 'RUNS = (("G7", "one_foot", "q4_g7_probs.npz"),)'),
                 ('RK, _ = ref_probs("q4_g4_probs.npz" if mode == "one_foot" else "q4_g4m_probs.npz")',
                  'RK, _ = ref_probs("q4_g6_probs.npz" if mode == "one_foot" else "q4_g6m_probs.npz")'),
                 ('_, RG = ref_probs("q4_g4_probs.npz" if mode == "one_foot" else "q4_g4m_probs.npz")',
                  '_, RG = ref_probs("q4_g6_probs.npz" if mode == "one_foot" else "q4_g6m_probs.npz")'),
                 ('rk = f"(G4 {', 'rk = f"(G6 {'), ('rg = f"(G4 {', 'rg = f"(G6 {')):
    assert src4.source.count(old) == 1, old
    src4.source = src4.source.replace(old, new)
notebook(cells, "q4_last8_src.ipynb", gpu=False)
GOAL_CELL = r"""

# G8: the goal side is canonical instead of the kicking foot. A clip whose goal is on the LEFT of the image is replaced by its
# proper mirror image (joints swapped, x flipped, kicking foot and labels mirrored), so every row has the goal at +x, the
# kicker's left on the near side and labels in that world; predictions of mirrored rows are mirrored back. The 2D features
# stay in image coordinates, so without this the model has to learn every left/right relation twice (once per goal side).
GOALL = SIDE < 0
FS = pd.DataFrame(np.where(GOALL[:, None], FM.values, FX.values), columns=FX.columns)
YKS = np.where(GOALL, FLIP[np.clip(yk, 0, 2)], yk)
YGS = np.where(GOALL, FLIP[np.clip(yg, 0, 2)], yg)
print(f"goal on the left of the image (mirrored) for {GOALL.mean():.1%} of the clips")
"""
TTA_CELL = r"""
# G10 — test-time augmentation (step 11l): the kicker's last three grid points and the goalkeeper's last two become the mean
# over the direct estimate, the mirror-image estimates (mirrored back) and the box-scaled / box-shifted ones
zt = np.load(find_one("q4_j3d_tta.npz"), allow_pickle=True)
ot = pd.Series(np.arange(len(zt["clip"])), index=zt["clip"]).reindex(C["clip"]).values
KA, GA = kp3(zt["xk"][ot]), kp3(zt["xg"][ot])                       # (N, 3, 3, 70, 3) / (N, 2, 3, 70, 3): grid point x aug (s, h, m)
KA[~zt["mk"][ot]], GA[~zt["mg"][ot]] = np.nan, np.nan
mirror_back = lambda K: K[..., FLIP70, :] * np.array([-1, 1, 1], np.float32)
KA[:, :, 2], GA[:, :, 2] = mirror_back(KA[:, :, 2]), mirror_back(GA[:, :, 2])
KM0b = mirror_back(KM0)[:, None]                                     # step 11f's mirror-image estimate of the last frame
noise = np.nanmean(np.abs(KA[:, 0, 0] - K3[:, 0]))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    n_est = np.zeros(N)
    for t in range(3):
        ests = [K3[:, t][:, None], KA[:, t, 0][:, None], KA[:, t, 1][:, None], KA[:, t, 2][:, None]] + ([KM0b] if t == 0 else [])
        stack_ = np.concatenate(ests, 1)
        n_est += np.isfinite(stack_[:, :, 0, 0]).sum(1)
        K3[:, t] = np.nanmean(stack_, 1)
    for t in range(2):
        stack_ = np.concatenate([G3K[:, t][:, None], GA[:, t, 0][:, None], GA[:, t, 2][:, None]], 1)
        n_est += np.isfinite(stack_[:, :, 0, 0]).sum(1)
        G3K[:, t] = np.nanmean(stack_, 1)
KM0[:] = np.nan                                                      # the mirror estimate is already in the mean
print(f"TTA: {n_est.mean():.1f} estimates per clip over the 5 averaged grid points (max 14); scaled-box vs direct estimate of the "
      f"kicker's last frame: mean |difference| {noise:.3f} (unit mean radius)")
"""
GOAL_FOLD = ('    elif mode == "goal":\n        Xtr, ytk, ytg = FS.iloc[tr], YKS[tr], YGS[tr]\n'
             '        tests = [(FS.iloc[te], GOALL[te])]\n    else:\n        Xtr = pd.concat([FX.iloc[tr], FM.iloc[tr]])')
for tag, run, fn, title in (("m", "mirror", "q4_g7m_probs.npz", "(mirror augmentation) — G7m:"),
                            ("c", "one_foot", "q4_g7c_probs.npz", "(centred features only) — G7c:"),
                            ("g", "goal", "q4_g8_probs.npz", "— G8: G7 with the goal side canonical (goal-left clips mirrored)"),
                            ("n", "goal", "q4_g8n_probs.npz", "— G8n: G6 with the goal side canonical (goal-left clips mirrored), no centring"),
                            ("t", "goal", "q4_g10_probs.npz", "— G10: G8n on test-time-augmented 3D bodies (step 11l)"),
                            ("tc", "goal", "q4_g10c_probs.npz", "— G10c: G8 (goal side canonical + source-centred) on test-time-augmented 3D bodies"),
                            ("ct", "one_foot", "q4_g11_probs.npz", "— G11: G7 (one kicking foot + source-centred) on test-time-augmented 3D bodies")):
    cc = copy.deepcopy(cells)
    name = {"g": "G8", "n": "G8n", "t": "G10", "tc": "G10c", "ct": "G11"}.get(tag, f"G7{tag}")
    reps = [('RUNS = (("G7", "one_foot", "q4_g7_probs.npz"),)', f'RUNS = (("{name}", "{run}", "{fn}"),)'),
            ("# Q4 · Step 10g — G7:", f"# Q4 · Step 10g {title}")]
    if tag == "c":
        reps.append(('CENTER_MODE = "both" ', 'CENTER_MODE = "only" '))
    if tag in ("n", "t"):
        reps.append(('CENTER_MODE = "both" ', 'CENTER_MODE = "none" '))
    if tag in ("g", "n", "t", "tc"):
        reps.append(('    else:\n        Xtr = pd.concat([FX.iloc[tr], FM.iloc[tr]])', GOAL_FOLD))
    if tag in ("t", "tc", "ct"):
        src2 = next(c for c in cc if "def kicker_frames(i):" in c.source)
        assert src2.source.count("def kicker_frames(i):") == 1
        src2.source = src2.source.replace("def kicker_frames(i):", TTA_CELL.strip() + "\n\n\ndef kicker_frames(i):")
        cc[0].source += ("\n\n**G10:** step 11l ran SAM 3D Body again on the kicker's last three grid points and the goalkeeper's last two "
                         "with a scaled box, a shifted box and the mirror image. Here every one of those grid points is the mean of all "
                         "its estimates (the direct one, step 11f's mirror-image one for the last frame, and the augmented ones), which "
                         "halves the estimator noise the geometry is read from. Extra input: **q4_j3d_tta** (`q4_j3d_tta.npz`).")
        cen_cell = next(c for c in cc if "CENTER_MODE = " in c.source)
        cen_cell.source = cen_cell.source.rstrip() + GOAL_CELL.rstrip("\n")
    for old, new in reps:
        assert sum(c.source.count(old) for c in cc) == 1, old
        for c in cc:
            c.source = c.source.replace(old, new)
    notebook(cc, f"q4_last8_src{tag}.ipynb", gpu=False)

# =============================================================================================== q4_j3d_lin3
# Step 11k: the linear models of step 11i (the strongest single kick models) with (r) the 3D keypoints rotated about the
# vertical into the goal frame measured in 3D (step 12's kicker -> goalkeeper direction = +x, as in G6), (c) every feature
# centred on its source video (label-free, transductive, as in G7), (b) raw + centred, and (rc) rotated + centred. CPU, minutes.
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Q4 · Step 11k — linear models in the goal frame and relative to the source video

Step 11i's logistic regression on SAM 3D Body's features is the strongest single kick model, but its 3D keypoints are in the camera frame of each clip (the goal to the left or to the right, at whatever azimuth the camera sits), and a linear model cannot undo that per clip. Two label-free corrections, each a few minutes on CPU: **r** — the 70 keypoints are rotated about the vertical so that the goal direction measured in 3D (step 12) is +x, as G6 does; **c** — every feature is centred on the mean over the clips of its source video (public and private alike, shrunk towards the global mean by n / (n + 3)), so a kicker is compared with the other kicks of the same shootout under the same camera; **b** keeps the raw features next to the centred ones; **rc** combines r and c. Models: **L3** (native five frames), **LG1** (kicker's 40 ms grid) and **LK1** (goalkeeper's grid), all C = 0.001. Inputs: the competition data, **q4_extract**, **q4_pose**, **q4_last5_j3d**, **q4_j3d_grid**, **q4_ball_axis**. Outputs: `q4_l3{r,c,b,rc}_probs.npz`, `q4_lg1{r,c,b,rc}_probs.npz`, `q4_lk1{r,c,b,rc}_probs.npz`.
""")
cells.append(nbf.v4.new_code_cell(setup_src))
code(r"""
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
z3 = np.load(find_one("q4_j3d_feats.npz"), allow_pickle=True)
o3 = pd.Series(np.arange(len(z3["clip"])), index=z3["clip"]).reindex(C["clip"]).values
X5, M5, DTOK = z3["x"][o3].astype(np.float32), z3["mask"][o3], int(z3["ntok"])
zg = np.load(find_one("q4_j3d_grid.npz"), allow_pickle=True)
og = pd.Series(np.arange(len(zg["clip"])), index=zg["clip"]).reindex(C["clip"]).values
XK, MK, XG, MG, KFLIP, SIDE = (zg[k][og] for k in ("xk", "mk", "xg", "mg", "kflip", "side"))
assert int(zg["ntok"]) == DTOK
XK, XG = XK[:, ::-1].astype(np.float32), XG[:, ::-1].astype(np.float32)     # oldest -> newest, like X5
MK, MG = MK[:, ::-1].copy(), MG[:, ::-1].copy()
for M_ in (M5, MK, MG):
    M_[~M_.any(1)] = True                            # clips without the player keep an all-zero sequence
za = np.load(find_one("q4_axis.npz"), allow_pickle=True)
oa = pd.Series(np.arange(len(za["clip"])), index=za["clip"]).reindex(C["clip"]).values
DAX = (za["cam_t"][oa][:, 1] - za["cam_t"][oa][:, 0]).astype(np.float64)
AZ = np.arctan2(DAX[:, 2], DAX[:, 0])                # azimuth of the goal direction in the clip's own orientation
AX_OK = np.isfinite(AZ)
AZ = np.where(AX_OK, AZ, np.where(SIDE < 0, np.pi, 0.0))      # else the image axis
SRC = C["source_id"].values
CSHRINK = 3.0
use = set(TODO)
print(f"native {X5.shape}, kicker grid {XK.shape} ({MK.mean():.1%} present), goalkeeper grid {XG.shape} ({MG.mean():.1%} present); "
      f"goal axis from 3D for {AX_OK.mean():.1%} of the clips")


def rotated(X, flipped):
    # the 70 keypoints (camera frame of the orientation the features were computed in) rotated about the vertical so
    # that the goal direction is +x; a mirrored orientation reverses the azimuth. The pose token and parameters stay.
    phi = np.where(flipped, np.pi - AZ, AZ)
    c, s = np.cos(phi).astype(np.float32)[:, None, None], np.sin(phi).astype(np.float32)[:, None, None]
    out = X.copy()
    K = out[..., DTOK:DTOK + 210].reshape(X.shape[:-1] + (70, 3)).copy()
    x, z = K[..., 0].copy(), K[..., 2].copy()
    K[..., 0], K[..., 2] = x * c + z * s, -x * s + z * c
    out[..., DTOK:DTOK + 210] = K.reshape(X.shape[:-1] + (210,))
    return out


def centred(F):
    # every column minus the mean over the clips of its source video, shrunk towards the global mean
    out = F.astype(np.float64).copy()
    mug = out.mean(0)
    for s_ in np.unique(SRC):
        rows = np.where(SRC == s_)[0]
        n = len(rows)
        out[rows] -= (n * out[rows].mean(0) + CSHRINK * mug) / (n + CSHRINK)
    return out.astype(np.float32)


def linear_fit_predict(X, M, tr, te, flipped, C_reg=0.001, mode=""):
    # logistic regression on the last frame and the mean over the frames, standardised on the training fold;
    # flipped: clips whose features are in a mirrored orientation (labels mirrored for training, predictions mirrored back)
    m = M[..., None].astype(np.float32)
    F = np.concatenate([X[:, -1], (X * m).sum(1) / np.maximum(m.sum(1), 1)], 1)
    if "c" in mode:
        F = centred(F)
    elif "b" in mode:
        F = np.concatenate([F, centred(F)], 1)
    Ftr, Fte = F[tr], F[te]
    sc = StandardScaler().fit(Ftr)
    out = []
    for y in (yk, yg):
        yf = np.where(flipped, FLIP[np.clip(y, 0, 2)], y)
        model = LogisticRegression(C=C_reg, max_iter=3000).fit(sc.transform(Ftr), yf[tr].astype(int))
        p = np.zeros((len(te), 3))
        p[:, model.classes_.astype(int)] = model.predict_proba(sc.transform(Fte))
        out.append(p)
    pk, pg = out
    back = flipped[te]
    pk[back], pg[back] = pk[back][:, FLIP], pg[back][:, FLIP]
    return pk, pg


def run(name, X, M, fn, flipped, **kw):
    PK, PG = np.zeros((N, 3)), np.zeros((N, 3))
    trp, tq = np.array([i for i in P if i in use]), np.array([i for i in Q if i in use])
    t0, folds = time.time(), []
    for f, (tr, va) in enumerate(FOLDS):
        tr, va = np.array([i for i in tr if i in use]), np.array([i for i in va if i in use])
        if len(va) == 0 or len(tr) < 8:
            continue
        PK[va], PG[va] = linear_fit_predict(X, M, tr, va, flipped, **kw)
        folds.append((PK[va].argmax(1) == yk[va]).mean() if name[1] != "K" else (PG[va].argmax(1) == yg[va]).mean())
    PK[tq], PG[tq] = linear_fit_predict(X, M, trp, tq, flipped, **kw)
    ak, ag = (PK[trp].argmax(1) == yk[trp]).mean(), (PG[trp].argmax(1) == yg[trp]).mean()
    print(f"{name}: kick {ak:.4f}, keeper {ag:.4f} (folds {' '.join(f'{a:.3f}' for a in folds)}), {(time.time() - t0) / 60:.1f} min", flush=True)
    np.savez_compressed(f"{OUT}/{fn}", clip=C["clip"].values, kick=PK, keeper=PG)


X5r, XKr, XGr = rotated(X5, UNI), rotated(XK, UNI), rotated(XG, KFLIP)
for tag, mode in (("r", "r"), ("c", "c"), ("b", "b"), ("rc", "rc")):
    rot = "r" in mode
    run(f"L3{tag}", X5r if rot else X5, M5, f"q4_l3{tag}_probs.npz", UNI, C_reg=0.001, mode=mode)
    run(f"LG1{tag}", XKr if rot else XK, MK, f"q4_lg1{tag}_probs.npz", UNI, C_reg=0.001, mode=mode)
    run(f"LK1{tag}", XGr if rot else XG, MG, f"q4_lk1{tag}_probs.npz", KFLIP, C_reg=0.001, mode=mode)
""")
notebook(cells, "q4_j3d_lin3.ipynb", gpu=False)

# =============================================================================================== q4_j3d_tta
# Step 11l: test-time augmentation for SAM 3D Body on the frames that matter most — the kicker's last three grid points
# and the goalkeeper's last two — with a looser box, a shifted box and the mirror image. The direct estimate and the
# mirror-image one differ by 0.042 of the body radius (step 11f), so averaging several estimates is a real denoiser for
# the geometry models. GPU, about 80 minutes.
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Q4 · Step 11l — SAM 3D Body with test-time augmentation on the last frames

Step 11f measured a mean difference of 0.042 (bodies scaled to unit mean radius) between SAM 3D Body's direct estimate of the kicker's last frame and its estimate from the mirror image — estimator noise of the same order as the cues the geometry models read (the foot's direction, the hips' yaw). Averaging independent estimates is the direct remedy. This notebook runs the estimator again on the frames that matter most, each time with a different view of the same pixels:

* the **kicker** at 0, −40 and −80 ms: a box scaled 1.2× (**s**), a box shifted up by 10 % of its height (**h**, last frame only) and the **mirror image** (**m**, the two earlier points; the last frame's mirror estimate already exists in step 11f);
* the **goalkeeper** at 0 and −40 ms: **s** and **m** at the last point, **m** at the earlier one.

Same orientation conventions as step 11f (one kicking foot for the kicker, the canonical orientation for the goalkeeper; a mirror job is the mirror of that orientation). Same features per estimate (pose token, 70 3D keypoints, global rotation, body pose parameters). Inputs: the competition data, **q4_extract**, **q4_pose**, **q4_j3d_grid**; the Kaggle secret `HF_TOKEN`. Output: `q4_j3d_tta.npz` — `xk` (N, 3, 3, D) and `xg` (N, 2, 3, D) with the augmentation axis s / h / m, masks `mk` / `mg`.
""")
cells.append(nbf.v4.new_code_cell(setup_src))
cells.append(nbf.v4.new_code_cell(frames_src))
md(r"""
## 1. Access check, then one SAM 3D Body copy per GPU
""")
cells.append(nbf.v4.new_code_cell(load_src))

md(r"""
## 2. The frames and their augmentations
""")
code(r"""
GDT, NK, NG = 0.04, 6, 4                             # step 11f's grid
NB = 13
NL = NB                                              # read_last keeps the last NL frames
zg = np.load(find_one("q4_j3d_grid.npz"), allow_pickle=True)
og = pd.Series(np.arange(len(zg["clip"])), index=zg["clip"]).reindex(C["clip"]).values
DTOK, D3 = int(zg["ntok"]), int(zg["xk"].shape[2])
KFLIP = zg["kflip"][og]
grid_idx = lambda fps, n: [min(int(round(GDT * k * fps)), NB - 1) for k in range(n)]
AUG = {"s": 0, "h": 1, "m": 2}
JOBS = {"k": {0: ("s", "h"), 1: ("s", "m"), 2: ("s", "m")}, "g": {0: ("s", "m"), 1: ("m",)}}   # grid point -> augmentations
TK, TG = 3, 2


def augment(B, aug, W, H):
    x0, y0, x1, y1 = [float(v) for v in B]
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    if aug == "s":
        w, h = 1.2 * w, 1.2 * h
    elif aug == "h":
        cy -= 0.1 * h
    return [max(cx - w / 2, 0.0), max(cy - h / 2, 0.0), min(cx + w / 2, W), min(cy + h / 2, H)]


def frames_of(i):
    # jobs = (role, grid point, augmentation, RGB frame, box) for the kicker's last three and the goalkeeper's last two
    # grid points; the orientation is step 11f's (one kicking foot / the goalkeeper's canonical one), mirrored for "m"
    try:
        frames, fps = read_last(PATHS[i], float(C["fps"].iloc[i]))
    except Exception:
        frames = None
    if frames is None:
        return i, None
    H, W = frames[0].shape[:2]
    idx = {"k": grid_idx(fps, NK)[:TK], "g": grid_idx(fps, NG)[:TG]}
    jobs = []
    for role in ("k", "g"):
        for t, j in enumerate(idx[role]):
            B0 = boxes_at(i, [j / fps])[0 if role == "k" else 1][0]
            if not np.isfinite(B0[0]):
                continue
            im0 = cv2.cvtColor(frames[-1 - j], cv2.COLOR_BGR2RGB)
            base_flip = bool(UNI[i]) if role == "k" else bool(KFLIP[i])
            for aug in JOBS[role][t]:
                B = augment(B0, aug, W, H)
                if base_flip != (aug == "m"):
                    im, B = np.ascontiguousarray(im0[:, ::-1]), [W - B[2], B[1], W - B[0], B[3]]
                else:
                    im = im0
                jobs.append((role, t, aug, im, np.asarray(B, np.float32)))
    return i, jobs


def set_dtype(g, dt):
    torch.cuda.set_device(g)
    m = ESTS[g].model
    if dt == torch.float32:
        m.backbone.float()
    else:
        m._set_fp16(m.backbone, dt)                  # the model's own conversion: norm layers stay in fp32
    m.backbone_dtype = dt


def timed(g):
    torch.cuda.set_device(g)
    body(g, *SAMPLES[0])                             # warm-up
    t = time.time()
    out = [body(g, im, b) for im, b in SAMPLES]
    return out, (time.time() - t) / len(SAMPLES)


SAMPLES = []
for i in TODO[:60]:
    _, jobs = frames_of(i)
    if jobs:
        SAMPLES += [(im, B) for role, t, aug, im, B in jobs][:2]
    if len(SAMPLES) >= 8:
        break
for g in range(NGPU):
    set_dtype(g, torch.float32)
ref, sec = timed(0)
assert len(vec(ref[0])) == D3 and len(ref[0][0]) == DTOK, (len(vec(ref[0])), D3, len(ref[0][0]), DTOK)
PREC, ok16 = torch.float32, False
if NGPU > 1:
    try:
        set_dtype(1, torch.float16)
        half, sec16 = timed(1)
        err = max(float(np.abs(a[1] - b[1]).max()) for a, b in zip(ref, half))
        finite = all(np.isfinite(vec(b)).all() for b in half)
        print(f"fp32 {sec:.2f} s per frame, fp16 {sec16:.2f} s; largest 3D keypoint difference fp16 vs fp32 {err:.3f}", flush=True)
        ok16 = finite and err < 0.05 and sec16 < sec
    except Exception as e:
        print(f"fp16 failed, staying in fp32: {repr(e)[:300]}", flush=True)
    if ok16:
        PREC, sec = torch.float16, sec16
        set_dtype(0, torch.float16)
    else:
        set_dtype(1, torch.float32)
n_jobs = sum(len(a) for a in JOBS["k"].values()) + sum(len(a) for a in JOBS["g"].values())
print(f"precision {PREC}; {n_jobs} estimates per clip -> about {len(TODO) * n_jobs * sec / max(NGPU, 1) / 60:.0f} min", flush=True)
""")

md(r"""
## 3. Extraction
""")
code(r"""
XK, MK = np.zeros((N, TK, 3, D3), np.float32), np.zeros((N, TK, 3), bool)
XG, MG = np.zeros((N, TG, 3, D3), np.float32), np.zeros((N, TG, 3), bool)
DONE, FAIL = np.zeros(N, bool), [0] * NGPU


def prefetch(items, depth=3):
    q = queue.Queue(depth)

    def run():
        for i in items:
            try:
                q.put(frames_of(i))
            except Exception:
                q.put((i, None))
        q.put(None)

    threading.Thread(target=run, daemon=True).start()
    while (x := q.get()) is not None:
        yield x


def worker(g, clips):
    torch.cuda.set_device(g)
    for n, (i, jobs) in enumerate(prefetch(clips)):
        for role, t, aug, im, B in (jobs or []):
            try:
                v = vec(body(g, im, B))
            except Exception as e:
                FAIL[g] += 1
                if FAIL[g] <= 3:
                    print(f"GPU {g}: clip {i} {role}{t}{aug} failed: {repr(e)[:300]}", flush=True)
                continue
            if role == "k":
                XK[i, t, AUG[aug]], MK[i, t, AUG[aug]] = v, True
            else:
                XG[i, t, AUG[aug]], MG[i, t, AUG[aug]] = v, True
        DONE[i] = True
        if g == 0 and (n + 1) % 50 == 0:
            print(f"SAM 3D Body TTA: {int(DONE.sum())}/{len(TODO)} clips, {(time.time() - t0) / 60:.1f} min, {sum(FAIL)} failed estimates", flush=True)


t0 = time.time()
threads = [threading.Thread(target=worker, args=(g, TODO[g::NGPU])) for g in range(NGPU)]
for th in threads:
    th.start()
for th in threads:
    th.join()
left = [i for i in TODO if not DONE[i]]
if left:
    print(f"{len(left)} clips left over, finishing them on GPU 0", flush=True)
    worker(0, left)
done = np.array(TODO)
# how different the augmented estimates are from step 11f's direct ones (bodies scaled to unit mean radius)
MHR = ["nose", "left-eye", "right-eye", "left-ear", "right-ear", "left-shoulder", "right-shoulder", "left-elbow", "right-elbow",
       "left-hip", "right-hip", "left-knee", "right-knee", "left-ankle", "right-ankle", "left-big-toe-tip", "left-small-toe-tip",
       "left-heel", "right-big-toe-tip", "right-small-toe-tip", "right-heel"] + \
      [f"right-{f}-{p}" for f in ("thumb", "index", "middle", "ring", "pinky") for p in ("tip", "first-joint", "second-joint", "third-joint")] + \
      ["right-wrist"] + \
      [f"left-{f}-{p}" for f in ("thumb", "index", "middle", "ring", "pinky") for p in ("tip", "first-joint", "second-joint", "third-joint")] + \
      ["left-wrist", "left-olecranon", "right-olecranon", "left-cubital-fossa", "right-cubital-fossa", "left-acromion", "right-acromion", "neck"]
J = {n: i for i, n in enumerate(MHR)}
FLIP70 = np.array([J[n.replace("left-", "@").replace("right-", "left-").replace("@", "right-")] for n in MHR])
kp = lambda x: x[..., DTOK:DTOK + 210].reshape(x.shape[:-1] + (70, 3))
K0 = kp(zg["xk"][og][:, 0].astype(np.float32))      # the direct estimate of the kicker's last frame
M0 = zg["mk"][og][:, 0]
for aug, name in (("s", "scaled box"), ("h", "shifted box")):
    ok = done[M0[done] & MK[done, 0, AUG[aug]]]
    print(f"kicker last frame, {name} vs direct: mean |difference| {np.abs(kp(XK[ok, 0, AUG[aug]]) - K0[ok]).mean():.3f} on {len(ok)} clips", flush=True)
ok = done[M0[done] & MK[done, 1, AUG['m']]]
print(f"SAM 3D Body TTA: {len(TODO)} clips in {(time.time() - t0) / 60:.1f} min, {sum(FAIL)} failed estimates | kicker estimates present "
      f"{MK[done].mean(0).round(3).tolist()} (t x aug), goalkeeper {MG[done].mean(0).round(3).tolist()}", flush=True)
np.savez_compressed(f"{OUT}/q4_j3d_tta.npz", clip=C["clip"].values, xk=XK.astype(np.float16), mk=MK, xg=XG.astype(np.float16), mg=MG,
                    ntok=DTOK, augs=np.array(["s", "h", "m"]), jobs=str(JOBS))
ESTS.clear()
torch.cuda.set_device(0)
torch.cuda.empty_cache()
""")
notebook(cells, "q4_j3d_tta.ipynb", gpu=True)

# =============================================================================================== q4_last8_self
# Step 10h: self-training. The private clips come from sources the model never sees; inside every fold the fold's own model
# pseudo-labels the private clips (never the held-out public fold), the confident ones are added to the training set, and
# the model is refitted. G12a = the same one-seed model without pseudo-labels (the control), G12b = with them. CPU.
cells = copy.deepcopy(g6)
cells[0].source = cells[0].source.replace("# Q4 · Step 10f — G6: G4 with the goal direction measured in 3D",
                                          "# Q4 · Step 10h — G12: G6 with self-training on the private clips") + r"""

**This notebook (step 10h):** the private clips come from sources the model never sees in training. Self-training lets the model adapt to them without any label: inside every fold the fold's own model (trained on four public folds) predicts the **private** clips, the confident predictions (probability ≥ 0.6) are added to the training set as pseudo-labels, and the model is refitted before it is scored on the held-out public fold — so the out-of-fold score stays honest (the held-out fold is never pseudo-labelled). For the private predictions the same is done with the model trained on all public clips. **G12a** is the identical one-seed model without pseudo-labels (the control), **G12b** with them; three seeds became one so that both fit in a session. Everything else is G6. Outputs: `q4_g12a_probs.npz`, `q4_g12b_probs.npz`.
"""
src4 = next(c for c in cells if 'RUNS = (("G6", "one_foot", "q4_g6_probs.npz"),)' in c.source)
for old, new in (('RUNS = (("G6", "one_foot", "q4_g6_probs.npz"),)',
                  'RUNS = (("G12a", "one_foot", "q4_g12a_probs.npz", False), ("G12b", "one_foot", "q4_g12b_probs.npz", True))\n'
                  'PSEUDO_TAU, PSEUDO_N = 0.6, []'),
                 ("def fit_models(X, y, use_cols, seeds=(0, 1, 2)):", "def fit_models(X, y, use_cols, seeds=(0,)):"),
                 ("def fold(tr, te, mode):", "def fold(tr, te, mode, pseudo=False):"),
                 ("    for use_cols, basic, y, ok in ((KCOLS, KBASIC, ytk, QK[te]), (GCOLS, GBASIC, ytg, QG[te])):\n"
                  "        full, base = fit_models(Xtr, y, use_cols), fit_models(Xtr, y, basic)\n",
                  "    for use_cols, basic, y, ok, okq in ((KCOLS, KBASIC, ytk, QK[te], QK[Q]), (GCOLS, GBASIC, ytg, QG[te], QG[Q])):\n"
                  "        full, base = fit_models(Xtr, y, use_cols), fit_models(Xtr, y, basic)\n"
                  "        if pseudo:                                   # the private clips, labelled by this fold's own model\n"
                  "            Xq = FU.iloc[Q]\n"
                  "            pq = np.where(okq[:, None], proba(full, Xq, use_cols), proba(base, Xq, basic))\n"
                  "            keep = np.where(pq.max(1) >= PSEUDO_TAU)[0]\n"
                  "            Xtr2, y2 = pd.concat([Xtr, Xq.iloc[keep]]), np.r_[y, pq.argmax(1)[keep]]\n"
                  "            full, base = fit_models(Xtr2, y2, use_cols), fit_models(Xtr2, y2, basic)\n"
                  "            PSEUDO_N.append(len(keep))\n"),
                 ("for name, mode, fn in RUNS:", "for name, mode, fn, pseudo in RUNS:"),
                 ("        PK[va], PG[va] = fold(tr, va, mode)\n", "        PK[va], PG[va] = fold(tr, va, mode, pseudo)\n"),
                 ("    PK[tq], PG[tq] = fold(trp, tq, mode)\n",
                  "    PK[tq], PG[tq] = fold(trp, tq, mode, pseudo)\n"
                  "    if pseudo:\n        print(f\"{name}: pseudo-labelled private clips per fit (kick, keeper alternating): {PSEUDO_N}\", flush=True)\n")):
    assert src4.source.count(old) == 1, old
    src4.source = src4.source.replace(old, new)
notebook(cells, "q4_last8_self.ipynb", gpu=False)

# =============================================================================================== q4_last8_alt
# Step 10i: other learners on G6's feature matrix — a logistic regression on the standardised geometry, extra-trees and
# LightGBM — for stack diversity (every CatBoost variant of the day sits inside fold noise of G6). CPU, under an hour.
cells = copy.deepcopy(g6)
cells[0].source = cells[0].source.replace("# Q4 · Step 10f — G6: G4 with the goal direction measured in 3D",
                                          "# Q4 · Step 10i — GL / GX / GB: other learners on G6's features") + r"""

**This notebook (step 10i):** the same feature matrix as G6 (2D keypoint geometry of the last eight frames, SAM 3D Body geometry of both players on the 40 ms grid in the 3D goal frame, one kicking foot), but three other learners instead of CatBoost, so that the stack gets members with different error patterns: **GL** a logistic regression on the standardised, median-imputed features (C = 0.01), **GX** extra-trees (800 trees, two seeds), **GB** LightGBM (600 rounds, 15 leaves, three seeds). No fallback model; missing values are imputed with the training fold's medians. Outputs: `q4_gl_probs.npz`, `q4_gx_probs.npz`, `q4_gb_probs.npz`.
"""
i3 = next(k for k, c in enumerate(cells) if c.source.startswith("## 3. CatBoost"))
cells[i3] = nbf.v4.new_markdown_cell("## 3. Logistic regression, extra-trees and LightGBM on the same features")
cells[i3 + 1] = nbf.v4.new_code_cell(r"""
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
try:
    import lightgbm as lgb
except ImportError:
    pip("lightgbm")
    import lightgbm as lgb
RUNS = (("GL", "q4_gl_probs.npz"), ("GX", "q4_gx_probs.npz"), ("GB", "q4_gb_probs.npz"))


def impute(Xtr, Xte):
    med = Xtr.median()
    return Xtr.fillna(med).fillna(0.0).values, Xte.fillna(med).fillna(0.0).values


def fit3(model, Xtr, y, Xte):
    model.fit(Xtr, y.astype(int))
    p = np.zeros((len(Xte), 3))
    p[:, np.asarray(model.classes_).astype(int)] = model.predict_proba(Xte)
    return p


def fold_alt(tr, te, kind):
    # one kicking foot (left-footed kickers mirrored, labels mirrored for training, predictions mirrored back)
    out = []
    for use_cols, y in ((KCOLS, YKU), (GCOLS, YGU)):
        Xtr, Xte = impute(FU.iloc[tr][use_cols], FU.iloc[te][use_cols])
        if kind == "GL":
            sc = StandardScaler().fit(Xtr)
            p = fit3(LogisticRegression(C=0.01, max_iter=5000), sc.transform(Xtr), y[tr], sc.transform(Xte))
        elif kind == "GX":
            p = np.mean([fit3(ExtraTreesClassifier(n_estimators=800, min_samples_leaf=3, max_features=0.3, n_jobs=4, random_state=s),
                              Xtr, y[tr], Xte) for s in (0, 1)], 0)
        else:
            p = np.mean([fit3(lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=15, colsample_bytree=0.3, subsample=0.8,
                                                 subsample_freq=1, min_child_samples=20, reg_lambda=5.0, random_state=s, verbose=-1, n_jobs=4),
                              Xtr, y[tr], Xte) for s in (0, 1, 2)], 0)
        back = UNI[te]
        p[back] = p[back][:, FLIP]
        out.append(p)
    return out


use = set(TODO)
trp, tq = np.array([i for i in P if i in use]), np.array([i for i in Q if i in use])
for name, fn in RUNS:
    PK, PG = np.zeros((N, 3)), np.zeros((N, 3))
    t0 = time.time()
    for f, (tr, va) in enumerate(FOLDS):
        tr, va = np.array([i for i in tr if i in use]), np.array([i for i in va if i in use])
        if len(va) == 0 or len(tr) < 8:
            continue
        PK[va], PG[va] = fold_alt(tr, va, name)
        ak, ag = (PK[va].argmax(1) == yk[va]).mean(), (PG[va].argmax(1) == yg[va]).mean()
        print(f"{name} fold {f + 1}: kick {ak:.3f}, keeper {ag:.3f}, score {0.7 * ak + 0.3 * ag:.4f}, {(time.time() - t0) / 60:.1f} min", flush=True)
    PK[tq], PG[tq] = fold_alt(trp, tq, name)
    ak, ag = (PK[trp].argmax(1) == yk[trp]).mean(), (PG[trp].argmax(1) == yg[trp]).mean()
    print(f"{name} out-of-fold: kick {ak:.4f}, keeper {ag:.4f}, score {0.7 * ak + 0.3 * ag:.4f} on {len(trp)} clips "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    np.savez_compressed(f"{OUT}/{fn}", clip=C["clip"].values, kick=PK, keeper=PG, quality=(QK & QG).astype(np.float32))
""".strip())
notebook(cells, "q4_last8_alt.ipynb", gpu=False)

# =============================================================================================== q4_j3d_grid2
# Step 11m: the 40 ms grid extended backwards — the kicker to -0.44 s (12 points), the goalkeeper to -0.28 s (8 points) —
# so that the 3D bodies cover the plant-foot landing and the last two steps, not only the last 0.2 s. Only the new grid
# points are run; step 11f's points are reused. GPU, about 80 minutes.
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Q4 · Step 11m — SAM 3D Body on a longer grid: the kicker back to −0.44 s, the goalkeeper to −0.28 s

Step 11f's grid stops at −0.20 s for the kicker and −0.12 s for the goalkeeper. The plant foot lands about 150–250 ms before contact and the hips turn during the last two steps, so the geometry models have only seen the tail of that movement in 3D (the 2D features reach further back, but only 133 ms at 60 fps). This notebook runs SAM 3D Body on the **kicker at −0.24 … −0.44 s** (six more points) and the **goalkeeper at −0.16 … −0.28 s** (four more), same orientation conventions and features as step 11f, and merges them with step 11f's points. Inputs: the competition data, **q4_extract**, **q4_pose**, **q4_j3d_grid**; the Kaggle secret `HF_TOKEN`. Output: `q4_j3d_grid2.npz` — `xk` (N, 12, D), `xg` (N, 8, D) with their masks, `xm0`/`mm0`, `kflip`, `side`, `fps`, `idxk`, `idxg`.
""")
cells.append(nbf.v4.new_code_cell(setup_src))
cells.append(nbf.v4.new_code_cell(frames_src))
md(r"""
## 1. Access check, then one SAM 3D Body copy per GPU
""")
cells.append(nbf.v4.new_code_cell(load_src))

md(r"""
## 2. The longer grid, and the frames still to run
""")
code(r"""
GDT, NK, NG = 0.04, 12, 8                            # the 40 ms grid: the kicker at 0 .. -0.44 s, the goalkeeper at 0 .. -0.28 s
NK0, NG0 = 6, 4                                      # step 11f's points, reused
NB = 28                                              # native frames read from the end: 0.44 s at 60 fps = 27 frames back
NL = NB                                              # read_last keeps the last NL frames
zg = np.load(find_one("q4_j3d_grid.npz"), allow_pickle=True)
og = pd.Series(np.arange(len(zg["clip"])), index=zg["clip"]).reindex(C["clip"]).values
DTOK, D3 = int(zg["ntok"]), int(zg["xk"].shape[2])
XK0, MK0 = zg["xk"][og].astype(np.float32), zg["mk"][og].copy()
XG0, MG0 = zg["xg"][og].astype(np.float32), zg["mg"][og].copy()
XM0, MM0, KFLIP, SIDE = zg["xm0"][og].astype(np.float32), zg["mm0"][og].copy(), zg["kflip"][og], zg["side"][og]
assert XK0.shape[1] == NK0 and XG0.shape[1] == NG0, (XK0.shape, XG0.shape)
grid_idx = lambda fps, n: [min(int(round(GDT * k * fps)), NB - 1) for k in range(n)]


def frames_of(i):
    # jobs = the kicker's grid points 6..11 and the goalkeeper's 4..7 (native frame index from the end, RGB frame, box),
    # in step 11f's orientations: the kicker mirrored when left-footed, the goalkeeper in his canonical orientation
    try:
        frames, fps = read_last(PATHS[i], float(C["fps"].iloc[i]))
    except Exception:
        frames = None
    if frames is None:
        return i, None
    W = frames[0].shape[1]
    idx_k, idx_g = grid_idx(fps, NK), grid_idx(fps, NG)
    need = {("k", j) for j in idx_k[NK0:]} | {("g", j) for j in idx_g[NG0:]}
    jobs = []
    for role, j in sorted(need):
        if j >= len(frames):                         # a clip shorter than the window
            continue
        B = boxes_at(i, [j / fps])[0 if role == "k" else 1][0]
        if not np.isfinite(B[0]):
            continue
        im = cv2.cvtColor(frames[-1 - j], cv2.COLOR_BGR2RGB)
        flip = bool(UNI[i]) if role == "k" else bool(KFLIP[i])
        if flip:
            im = np.ascontiguousarray(im[:, ::-1])
            B = [W - B[2], B[1], W - B[0], B[3]]
        jobs.append((role, j, im, np.asarray(B, np.float32)))
    return i, (fps, idx_k, idx_g, jobs)


def set_dtype(g, dt):
    torch.cuda.set_device(g)
    m = ESTS[g].model
    if dt == torch.float32:
        m.backbone.float()
    else:
        m._set_fp16(m.backbone, dt)                  # the model's own conversion: norm layers stay in fp32
    m.backbone_dtype = dt


def timed(g):
    torch.cuda.set_device(g)
    body(g, *SAMPLES[0])                             # warm-up
    t = time.time()
    out = [body(g, im, b) for im, b in SAMPLES]
    return out, (time.time() - t) / len(SAMPLES)


SAMPLES = []
for i in TODO[:60]:
    _, pack = frames_of(i)
    if pack is not None:
        SAMPLES += [(im, B) for role, j, im, B in pack[3]][:2]
    if len(SAMPLES) >= 8:
        break
for g in range(NGPU):
    set_dtype(g, torch.float32)
ref, sec = timed(0)
assert len(vec(ref[0])) == D3 and len(ref[0][0]) == DTOK, (len(vec(ref[0])), D3, len(ref[0][0]), DTOK)
PREC, ok16 = torch.float32, False
if NGPU > 1:
    try:
        set_dtype(1, torch.float16)
        half, sec16 = timed(1)
        err = max(float(np.abs(a[1] - b[1]).max()) for a, b in zip(ref, half))
        finite = all(np.isfinite(vec(b)).all() for b in half)
        print(f"fp32 {sec:.2f} s per frame, fp16 {sec16:.2f} s; largest 3D keypoint difference fp16 vs fp32 {err:.3f}", flush=True)
        ok16 = finite and err < 0.05 and sec16 < sec
    except Exception as e:
        print(f"fp16 failed, staying in fp32: {repr(e)[:300]}", flush=True)
    if ok16:
        PREC, sec = torch.float16, sec16
        set_dtype(0, torch.float16)
    else:
        set_dtype(1, torch.float32)
print(f"precision {PREC}; {NK - NK0 + NG - NG0} new estimates per clip -> about {len(TODO) * (NK - NK0 + NG - NG0) * sec / max(NGPU, 1) / 60:.0f} min", flush=True)
""")

md(r"""
## 3. Extraction and merge
""")
code(r"""
XK, MK = np.zeros((N, NK, D3), np.float32), np.zeros((N, NK), bool)
XG, MG = np.zeros((N, NG, D3), np.float32), np.zeros((N, NG), bool)
XK[:, :NK0], MK[:, :NK0], XG[:, :NG0], MG[:, :NG0] = XK0, MK0, XG0, MG0
FPS, IDXK, IDXG = zg["fps"][og].astype(np.float32), np.zeros((N, NK), np.int16), np.zeros((N, NG), np.int16)
DONE, FAIL = np.zeros(N, bool), [0] * NGPU


def prefetch(items, depth=3):
    q = queue.Queue(depth)

    def run():
        for i in items:
            try:
                q.put(frames_of(i))
            except Exception:
                q.put((i, None))
        q.put(None)

    threading.Thread(target=run, daemon=True).start()
    while (x := q.get()) is not None:
        yield x


def worker(g, clips):
    torch.cuda.set_device(g)
    for n, (i, pack) in enumerate(prefetch(clips)):
        if pack is not None:
            fps, idx_k, idx_g, jobs = pack
            IDXK[i], IDXG[i] = idx_k, idx_g
            for role, j, im, B in jobs:
                try:
                    v = vec(body(g, im, B))
                except Exception as e:
                    FAIL[g] += 1
                    if FAIL[g] <= 3:
                        print(f"GPU {g}: clip {i} {role}{j} failed: {repr(e)[:300]}", flush=True)
                    continue
                idx, X_, M_, n0 = (idx_k, XK, MK, NK0) if role == "k" else (idx_g, XG, MG, NG0)
                for k, jj in enumerate(idx):
                    if k >= n0 and jj == j:
                        X_[i, k], M_[i, k] = v, True
        DONE[i] = True
        if g == 0 and (n + 1) % 50 == 0:
            print(f"SAM 3D Body long grid: {int(DONE.sum())}/{len(TODO)} clips, {(time.time() - t0) / 60:.1f} min, {sum(FAIL)} failed frames", flush=True)


t0 = time.time()
threads = [threading.Thread(target=worker, args=(g, TODO[g::NGPU])) for g in range(NGPU)]
for th in threads:
    th.start()
for th in threads:
    th.join()
left = [i for i in TODO if not DONE[i]]
if left:
    print(f"{len(left)} clips left over, finishing them on GPU 0", flush=True)
    worker(0, left)
done = np.array(TODO)
print(f"SAM 3D Body long grid: {len(TODO)} clips in {(time.time() - t0) / 60:.1f} min, {sum(FAIL)} failed frames | kicker present per grid "
      f"point {MK[done].mean(0).round(3).tolist()} | goalkeeper {MG[done].mean(0).round(3).tolist()}", flush=True)
np.savez_compressed(f"{OUT}/q4_j3d_grid2.npz", clip=C["clip"].values, xk=XK.astype(np.float16), mk=MK, xm0=XM0.astype(np.float16), mm0=MM0,
                    xg=XG.astype(np.float16), mg=MG, kflip=KFLIP, side=SIDE, fps=FPS, idxk=IDXK, idxg=IDXG, ntok=DTOK, dt=GDT)
ESTS.clear()
torch.cuda.set_device(0)
torch.cuda.empty_cache()
""")
notebook(cells, "q4_j3d_grid2.ipynb", gpu=True)

# =============================================================================================== q4_last8_long
# Step 10j: G14 = G6 on step 11m's longer grid — the kicker's 3D geometry back to -0.44 s (the plant-foot landing and the
# last two steps), the goalkeeper's back to -0.28 s. G6's features are kept unchanged (same windows); the longer window adds
# the per-point geometry at -0.16 / -0.24 / -0.32 / -0.40 s, the change over the early window and over the whole window,
# and the trajectories of both ankles relative to the pelvis (the backswing, the plant foot's landing). CPU, ~3 hours.
cells = copy.deepcopy(g6)
cells[0].source = cells[0].source.replace("# Q4 · Step 10f — G6: G4 with the goal direction measured in 3D",
                                          "# Q4 · Step 10j — G14: G6 on the longer 3D grid (the kicker back to −0.44 s)") + r"""

**This notebook (step 10j):** G6's 3D geometry stops at −0.20 s for the kicker and −0.12 s for the goalkeeper, so the plant foot's landing (150–250 ms before contact) and the last two steps of the run-up were only visible through the 2D keypoints. Step 11m ran SAM 3D Body on six more grid points for the kicker (−0.24 … −0.44 s) and four more for the goalkeeper (−0.16 … −0.28 s). This notebook keeps **every G6 feature unchanged** (the same 0.20 s / 0.12 s windows) and adds, from the longer window: the per-point geometry at −0.16, −0.24, −0.32 and −0.40 s (−0.12, −0.20, −0.28 s for the goalkeeper), the change over the early window (−0.44 → −0.20 s) and over the whole window, and the trajectories of the kicking ankle and the plant ankle relative to the pelvis — displacements over 2–10 grid points, the top of the backswing (the kicking ankle's most backward point and when it happened), the plant foot's landing (the plant ankle's most forward point and when), ground-plane speeds — and the range and extreme of the hips' yaw over the window. Everything else is G6. Extra input: **q4_j3d_grid2** (`q4_j3d_grid2.npz`, which replaces `q4_j3d_grid.npz`). Output: `q4_g14_probs.npz`.
"""
# 1. the loader: the longer grid
src1 = next(c for c in cells if 'find_one("q4_j3d_grid.npz")' in c.source and "zg = np.load" in c.source)
assert src1.source.count('find_one("q4_j3d_grid.npz")') == 1
src1.source = src1.source.replace('find_one("q4_j3d_grid.npz")', 'find_one("q4_j3d_grid2.npz")')
old = "NK3, NG3 = XK.shape[1], XG.shape[1]                  # grid points, index 0 = the last frame\n"
assert src1.source.count(old) == 1
src1.source = src1.source.replace(old, old + "NK0, NG0 = 6, 4                                      # step 11f's grid = G6's windows\n"
                                             "assert NK3 == 12 and NG3 == 8, (NK3, NG3)\n")
# 2. the kicker: G6's windows unchanged, the longer window on top
src2 = next(c for c in cells if "def kicker_frames(i):" in c.source)
old = ("    span, span1 = GDT * (NK3 - 1), GDT               # 0.20 s and 0.04 s in every clip\n"
       "    for key in VEL:\n"
       "        a, b, c = per[-1][key], per[0][key], per[-2][key]\n")
new = ("    span, span1 = GDT * (NK0 - 1), GDT               # G6's windows: 0.20 s and 0.04 s in every clip\n"
       "    for key in VEL:\n"
       "        a, b, c = per[-1][key], per[-NK0][key], per[-2][key]\n")
assert src2.source.count(old) == 1
src2.source = src2.source.replace(old, new)
old = '    f["d3_fps"] = FPS[i]\n'
assert src2.source.count(old) == 1
src2.source = src2.source.replace(old, '    f.update(longwin(per, K, ef))\n' + old)
LONGWIN = r"""
LONG_T = (4, 6, 8, 10)                               # -0.16, -0.24, -0.32, -0.40 s
LONG_D = (2, 4, 6, 8, 10)                            # displacement windows, in grid points


def tmax(a):
    # grid index (0 = the last frame) of the maximum of a per-point series oldest -> newest; NaN if nothing is finite
    ok = np.isfinite(a)
    return float(len(a) - 1 - np.argmax(np.where(ok, a, -np.inf))) if ok.any() else np.nan


def nanext(a, fn):
    return float(fn(a[np.isfinite(a)])) if np.isfinite(a).any() else np.nan


def longwin(per, K, ef):
    # per: one() per grid point oldest -> newest; K: (NK3, 70, 3) in the same orientation (the goal at +x)
    f = {}
    for k in LONG_T:
        for key in VEL:
            f[f"d3_{key}_t{k}"] = per[-1 - k][key]
    for key in VEL:                                  # change over the whole window and over the early window
        a, b, c = per[-1][key], per[0][key], per[-NK0][key]
        d = wrap if key in ANG else (lambda u: u)
        f[f"d3_{key}_vl"], f[f"d3_{key}_ve"] = d(a - b) / (GDT * (NK3 - 1)), d(c - b) / (GDT * (NK3 - NK0))
    kick, plant = (LEG["right"], LEG["left"]) if ef > 0 else (LEG["left"], LEG["right"])
    mh = (K[:, J["left-hip"]] + K[:, J["right-hip"]]) / 2                 # (T, 3) the pelvis per grid point
    for tag, an in (("ka", kick[2]), ("pa", plant[2])):
        A = K[:, an] - mh                                                 # the ankle relative to the pelvis
        sp = np.linalg.norm(np.diff(A, axis=0)[:, [0, 2]], axis=1) / GDT  # ground-plane speed between grid points
        for k in LONG_D:
            f[f"d3_{tag}_dx{k}"], f[f"d3_{tag}_dy{k}"], f[f"d3_{tag}_dz{k}"] = A[-1] - A[-1 - k]
        f[f"d3_{tag}_spmax"], f[f"d3_{tag}_spmean"] = nanext(sp, np.max), nanext(sp, np.mean)
        f[f"d3_{tag}_tsp"] = tmax(sp)                                     # when it moved fastest
        f[f"d3_{tag}_xmax"], f[f"d3_{tag}_txmax"] = nanext(A[:, 0], np.max), tmax(A[:, 0])     # most forward point, when
        f[f"d3_{tag}_xmin"], f[f"d3_{tag}_txmin"] = nanext(A[:, 0], np.min), tmax(-A[:, 0])    # most backward point, when
        f[f"d3_{tag}_ymin"], f[f"d3_{tag}_tymin"] = nanext(A[:, 1], np.min), tmax(-A[:, 1])    # highest point (y down), when
    hy = np.array([p["hips_yaw"] for p in per], np.float64)
    rel = wrap(hy - hy[-1])                                               # the hips' yaw relative to the last frame
    f["d3_hipsyaw_min"], f["d3_hipsyaw_max"] = nanext(rel, np.min), nanext(rel, np.max)
    f["d3_hipsyaw_tmin"], f["d3_hipsyaw_tmax"] = tmax(-rel), tmax(rel)
    sy = np.array([p["sho_yaw"] for p in per], np.float64)
    rel = wrap(sy - sy[-1])
    f["d3_shoyaw_min"], f["d3_shoyaw_max"] = nanext(rel, np.min), nanext(rel, np.max)
    return f


def kicker_frames(i):"""
assert src2.source.count("def kicker_frames(i):") == 1
src2.source = src2.source.replace("def kicker_frames(i):", LONGWIN.strip())
# 3. the goalkeeper: G6's windows unchanged, the longer window on top
src3 = next(c for c in cells if "def featsg(i, mirror=False):" in c.source)
old = ("    span, span1 = GDT * (NG3 - 1), GDT\n"
       "    for key in GVEL:\n"
       "        a, b, c = per[-1][key], per[0][key], per[-2][key]\n"
       "        if key in GANG:\n"
       "            f[f\"g3_{key}_v\"], f[f\"g3_{key}_v1\"] = wrap(a - b) / span, wrap(a - c) / span1\n"
       "        else:\n"
       "            f[f\"g3_{key}_v\"], f[f\"g3_{key}_v1\"] = (a - b) / span, (a - c) / span1\n"
       "    return f\n")
new = ("    span, span1 = GDT * (NG0 - 1), GDT               # G6's windows: 0.12 s and 0.04 s\n"
       "    for key in GVEL:\n"
       "        a, b, c = per[-1][key], per[-NG0][key], per[-2][key]\n"
       "        if key in GANG:\n"
       "            f[f\"g3_{key}_v\"], f[f\"g3_{key}_v1\"] = wrap(a - b) / span, wrap(a - c) / span1\n"
       "        else:\n"
       "            f[f\"g3_{key}_v\"], f[f\"g3_{key}_v1\"] = (a - b) / span, (a - c) / span1\n"
       "    for k in (3, 5, 7):                              # -0.12, -0.20, -0.28 s\n"
       "        for key in GVEL:\n"
       "            f[f\"g3_{key}_t{k}\"] = per[-1 - k][key]\n"
       "    for key in GVEL:                                 # change over the whole window and over the early window\n"
       "        a, b, c = per[-1][key], per[0][key], per[-NG0][key]\n"
       "        d = wrap if key in GANG else (lambda u: u)\n"
       "        f[f\"g3_{key}_vl\"], f[f\"g3_{key}_ve\"] = d(a - b) / (GDT * (NG3 - 1)), d(c - b) / (GDT * (NG3 - NG0))\n"
       "    return f\n")
assert src3.source.count(old) == 1
src3.source = src3.source.replace(old, new)
# 4. the runs
src4 = next(c for c in cells if 'RUNS = (("G6", "one_foot", "q4_g6_probs.npz"),)' in c.source)
for old, new in (('RUNS = (("G6", "one_foot", "q4_g6_probs.npz"),)', 'RUNS = (("G14", "one_foot", "q4_g14_probs.npz"),)'),
                 ('RK, _ = ref_probs("q4_g4_probs.npz" if mode == "one_foot" else "q4_g4m_probs.npz")',
                  'RK, _ = ref_probs("q4_g6_probs.npz" if mode == "one_foot" else "q4_g6m_probs.npz")'),
                 ('_, RG = ref_probs("q4_g4_probs.npz" if mode == "one_foot" else "q4_g4m_probs.npz")',
                  '_, RG = ref_probs("q4_g6_probs.npz" if mode == "one_foot" else "q4_g6m_probs.npz")'),
                 ('rk = f"(G4 {', 'rk = f"(G6 {'), ('rg = f"(G4 {', 'rg = f"(G6 {')):
    assert src4.source.count(old) == 1, old
    src4.source = src4.source.replace(old, new)
notebook(cells, "q4_last8_long.ipynb", gpu=False)
g14 = copy.deepcopy(cells)

# =============================================================================================== q4_j3d_lin4
# Step 11n: the linear kick model (the best single kick model of step 11i) on the longer grid — the last frame plus the
# mean over the 12 points, or plus the means over the late and the early halves; the goalkeeper on his 8 points. CPU, minutes.
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Q4 · Step 11n — linear models on the longer 3D grid

Step 11i's logistic regression on SAM 3D Body's features (the last frame + the mean over the frames, standardised, C = 0.001) is the strongest single kick model. Step 11m extended the kicker's 40 ms grid to −0.44 s (12 points) and the goalkeeper's to −0.28 s (8 points); this notebook runs the same model on the longer sequences: **LG12** the kicker, last frame + mean over the 12 points; **LG12e** the kicker, last frame + the mean over the late six points + the mean over the early six (the run-up's last two steps as their own block); **LK8** / **LK8e** the same for the goalkeeper. Same source-grouped folds as every other step; one kicking foot (left-footed kickers mirrored), the goalkeeper in his canonical orientation. Inputs: the competition data, **q4_extract**, **q4_pose**, **q4_j3d_grid2**. Outputs: `q4_lg12_probs.npz`, `q4_lg12e_probs.npz`, `q4_lk8_probs.npz`, `q4_lk8e_probs.npz`.
""")
cells.append(nbf.v4.new_code_cell(setup_src))
code(r"""
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
zg = np.load(find_one("q4_j3d_grid2.npz"), allow_pickle=True)
og = pd.Series(np.arange(len(zg["clip"])), index=zg["clip"]).reindex(C["clip"]).values
XK, MK, XG, MG, KFLIP = (zg[k][og] for k in ("xk", "mk", "xg", "mg", "kflip"))
XK, XG = XK[:, ::-1].astype(np.float32), XG[:, ::-1].astype(np.float32)     # oldest -> newest
MK, MG = MK[:, ::-1].copy(), MG[:, ::-1].copy()
for M_ in (MK, MG):
    M_[~M_.any(1)] = True                            # clips without the player keep an all-zero sequence
use = set(TODO)
print(f"kicker grid {XK.shape} ({MK.mean():.1%} present; per point oldest -> newest {MK.mean(0).round(2).tolist()}), "
      f"goalkeeper grid {XG.shape} ({MG.mean():.1%} present)")


def pooled(X, M, split):
    # the last frame + the masked mean over all frames (split None) or over the late and the early halves (split = the
    # number of late frames)
    m = M[..., None].astype(np.float32)
    mean = lambda a, mm: (a * mm).sum(1) / np.maximum(mm.sum(1), 1)
    if split is None:
        return np.concatenate([X[:, -1], mean(X, m)], 1)
    return np.concatenate([X[:, -1], mean(X[:, -split:], m[:, -split:]), mean(X[:, :-split], m[:, :-split])], 1)


def linear_fit_predict(X, M, tr, te, flipped, split, C_reg=0.001):
    Ftr, Fte = pooled(X[tr], M[tr], split), pooled(X[te], M[te], split)
    sc = StandardScaler().fit(Ftr)
    out = []
    for y in (yk, yg):
        yf = np.where(flipped, FLIP[np.clip(y, 0, 2)], y)
        model = LogisticRegression(C=C_reg, max_iter=3000).fit(sc.transform(Ftr), yf[tr].astype(int))
        p = np.zeros((len(te), 3))
        p[:, model.classes_.astype(int)] = model.predict_proba(sc.transform(Fte))
        out.append(p)
    pk, pg = out
    back = flipped[te]
    pk[back], pg[back] = pk[back][:, FLIP], pg[back][:, FLIP]
    return pk, pg


def run(name, X, M, fn, flipped, split, **kw):
    PK, PG = np.zeros((N, 3)), np.zeros((N, 3))
    trp, tq = np.array([i for i in P if i in use]), np.array([i for i in Q if i in use])
    t0, folds = time.time(), []
    for f, (tr, va) in enumerate(FOLDS):
        tr, va = np.array([i for i in tr if i in use]), np.array([i for i in va if i in use])
        if len(va) == 0 or len(tr) < 8:
            continue
        PK[va], PG[va] = linear_fit_predict(X, M, tr, va, flipped, split, **kw)
        folds.append((PK[va].argmax(1) == yk[va]).mean() if name[1] != "K" else (PG[va].argmax(1) == yg[va]).mean())
    PK[tq], PG[tq] = linear_fit_predict(X, M, trp, tq, flipped, split, **kw)
    ak, ag = (PK[trp].argmax(1) == yk[trp]).mean(), (PG[trp].argmax(1) == yg[trp]).mean()
    print(f"{name}: kick {ak:.4f}, keeper {ag:.4f} (folds {' '.join(f'{a:.3f}' for a in folds)}), {(time.time() - t0) / 60:.1f} min", flush=True)
    np.savez_compressed(f"{OUT}/{fn}", clip=C["clip"].values, kick=PK, keeper=PG)


run("LG12", XK, MK, "q4_lg12_probs.npz", UNI, None)
run("LG12e", XK, MK, "q4_lg12e_probs.npz", UNI, 6)
run("LK8", XG, MG, "q4_lk8_probs.npz", KFLIP, None)
run("LK8e", XG, MG, "q4_lk8e_probs.npz", KFLIP, 4)
run("LG6", XK[:, -6:], MK[:, -6:], "q4_lg6_probs.npz", UNI, None)      # control: step 11i's LG1 on the same pipeline
""")
notebook(cells, "q4_j3d_lin4.ipynb", gpu=False)

# =============================================================================================== q4_last8_gb
# Step 10k: LightGBM on G6's features is as good as CatBoost (GB: kick .7015 vs G6 .6977) in 3 minutes instead of 2.5 hours,
# so the hyper-parameters can finally be searched, and the stack can get cheap diverse members: more seeds, slower learning,
# shallower / deeper trees, more feature randomness, extra-trees splits, mirror augmentation, 2D-only and 3D-only subsets. CPU.
cells = copy.deepcopy(g6)
cells[0].source = cells[0].source.replace("# Q4 · Step 10f — G6: G4 with the goal direction measured in 3D",
                                          "# Q4 · Step 10k — GB2 … GB3d: a LightGBM sweep on G6's features") + r"""

**This notebook (step 10k):** step 10i's LightGBM (**GB**: 600 rounds, 15 leaves, three seeds) matched CatBoost's G6 on the same features in 3 minutes instead of 2.5 hours. With a learner that fast the choices CatBoost never let us test are tried here, all on the same folds and the same median-imputed feature matrix (one kicking foot): **GB2** five seeds; **GB3** slower learning (1500 rounds at 0.012); **GB4** shallower trees (7 leaves); **GB5** deeper trees (31 leaves); **GB6** more feature randomness (12 % of the features per tree); **GB7** extra-trees splits; **GBm** mirror augmentation (both orientations of every training clip, the two orientations averaged at test time); **GB2d** the 2D features only (no SAM 3D Body geometry); **GB3d** the 3D geometry only (plus the box-only basics). Outputs: `q4_gb2_probs.npz` … `q4_gb3d_probs.npz`.
"""
i3 = next(k for k, c in enumerate(cells) if c.source.startswith("## 3. CatBoost"))
cells[i3] = nbf.v4.new_markdown_cell("## 3. LightGBM: seeds, learning rate, tree size, feature randomness, mirror augmentation, feature subsets")
cells[i3 + 1] = nbf.v4.new_code_cell(r"""
try:
    import lightgbm as lgb
except ImportError:
    pip("lightgbm")
    import lightgbm as lgb
BASE = dict(n_estimators=600, learning_rate=0.03, num_leaves=15, colsample_bytree=0.3, subsample=0.8, subsample_freq=1,
            min_child_samples=20, reg_lambda=5.0, verbose=-1, n_jobs=4)
RUNS = (("GB2", {}, (0, 1, 2, 3, 4), None, "one_foot"),
        ("GB3", dict(n_estimators=1500, learning_rate=0.012), (0, 1, 2), None, "one_foot"),
        ("GB4", dict(n_estimators=800, num_leaves=7), (0, 1, 2), None, "one_foot"),
        ("GB5", dict(n_estimators=400, num_leaves=31, min_child_samples=10), (0, 1, 2), None, "one_foot"),
        ("GB6", dict(n_estimators=900, colsample_bytree=0.12), (0, 1, 2), None, "one_foot"),
        ("GB7", dict(n_estimators=800, extra_trees=True), (0, 1, 2), None, "one_foot"),
        ("GBm", {}, (0, 1, 2), None, "mirror"),
        ("GB2d", {}, (0, 1, 2), "2d", "one_foot"),
        ("GB3d", {}, (0, 1, 2), "3d", "one_foot"))
is3d = lambda c: c.startswith(("d3_", "g3_", "ax_"))
SUBSETS = {None: (KCOLS, GCOLS),
           "2d": ([c for c in KCOLS if not is3d(c)], [c for c in GCOLS if not is3d(c)]),
           "3d": (list(dict.fromkeys(KBASIC + [c for c in KCOLS if is3d(c)])), list(dict.fromkeys(GBASIC + [c for c in GCOLS if is3d(c)])))}


def impute(Xtr, Xte):
    med = Xtr.median()
    return Xtr.fillna(med).fillna(0.0).values, Xte.fillna(med).fillna(0.0).values


def fit3(model, Xtr, y, Xte):
    model.fit(Xtr, y.astype(int))
    p = np.zeros((len(Xte), 3))
    p[:, np.asarray(model.classes_).astype(int)] = model.predict_proba(Xte)
    return p


def fold_gb(tr, te, params, seeds, subset, mode):
    # one kicking foot (left-footed kickers mirrored, predictions mirrored back) or mirror augmentation (both orientations of
    # every training clip; at test time the two orientations are averaged, the mirror-image one mirrored back)
    out = []
    for use_cols, y in zip(SUBSETS[subset], (YKU, YGU) if mode == "one_foot" else (yk, yg)):
        if mode == "one_foot":
            Xtr, ytr = FU.iloc[tr][use_cols], y[tr]
            tests = [(FU.iloc[te][use_cols], UNI[te])]
        else:
            Xtr, ytr = pd.concat([FX.iloc[tr][use_cols], FM.iloc[tr][use_cols]]), np.r_[y[tr], FLIP[y[tr]]]
            tests = [(FX.iloc[te][use_cols], np.zeros(len(te), bool)), (FM.iloc[te][use_cols], np.ones(len(te), bool))]
        p = np.zeros((len(te), 3))
        for Xte, back in tests:
            Atr, Ate = impute(Xtr, Xte)
            q = np.mean([fit3(lgb.LGBMClassifier(random_state=s, **{**BASE, **params}), Atr, ytr, Ate) for s in seeds], 0)
            q[back] = q[back][:, FLIP]
            p += q / len(tests)
        out.append(p)
    return out


use = set(TODO)
trp, tq = np.array([i for i in P if i in use]), np.array([i for i in Q if i in use])
SUMMARY = []
for name, params, seeds, subset, mode in RUNS:
    PK, PG = np.zeros((N, 3)), np.zeros((N, 3))
    t0, folds = time.time(), []
    for f, (tr, va) in enumerate(FOLDS):
        tr, va = np.array([i for i in tr if i in use]), np.array([i for i in va if i in use])
        if len(va) == 0 or len(tr) < 8:
            continue
        PK[va], PG[va] = fold_gb(tr, va, params, seeds, subset, mode)
        folds.append(((PK[va].argmax(1) == yk[va]).mean(), (PG[va].argmax(1) == yg[va]).mean()))
    PK[tq], PG[tq] = fold_gb(trp, tq, params, seeds, subset, mode)
    ak, ag = (PK[trp].argmax(1) == yk[trp]).mean(), (PG[trp].argmax(1) == yg[trp]).mean()
    print(f"{name}: kick {ak:.4f}, keeper {ag:.4f}, score {0.7 * ak + 0.3 * ag:.4f} on {len(trp)} clips | folds kick "
          f"{' '.join(f'{a:.3f}' for a, _ in folds)}, keeper {' '.join(f'{g:.3f}' for _, g in folds)} | "
          f"{len(SUBSETS[subset][0])}/{len(SUBSETS[subset][1])} features, {(time.time() - t0) / 60:.1f} min", flush=True)
    SUMMARY.append((name, ak, ag))
    np.savez_compressed(f"{OUT}/q4_{name.lower()}_probs.npz", clip=C["clip"].values, kick=PK, keeper=PG, quality=(QK & QG).astype(np.float32))
print("\n".join(f"{n:5s} kick {a:.4f} keeper {g:.4f} score {0.7 * a + 0.3 * g:.4f}" for n, a, g in SUMMARY))
""".strip())
notebook(cells, "q4_last8_gb.ipynb", gpu=False)
gb_cell = cells[i3 + 1].source

# =============================================================================================== q4_last8_longgb
# Step 10l: LightGBM on G14's long-window feature matrix — the long-window answer in minutes instead of G14's three hours,
# and two more stack members (mirror augmentation, slower learning). CPU, about 15 minutes.
cells = copy.deepcopy(g14)
cells[0].source = cells[0].source.replace("# Q4 · Step 10j — G14: G6 on the longer 3D grid (the kicker back to −0.44 s)",
                                          "# Q4 · Step 10l — GBL: LightGBM on G14's long-window features") + r"""

**This notebook (step 10l):** the same feature matrix as G14 (G6's features plus the longer 3D window: the plant-foot landing and the last two steps of the run-up, the goalkeeper back to −0.28 s), with step 10k's LightGBM instead of CatBoost: **GBL** five seeds, **GBLm** mirror augmentation, **GBL3** slower learning (1500 rounds at 0.012), **GBLx** each branch also given the other player's features (the kick model sees the goalkeeper's body and the goalkeeper model the kicker's). Median-imputed features, no fallback model. Outputs: `q4_gbl_probs.npz`, `q4_gblm_probs.npz`, `q4_gbl3_probs.npz`.
"""
i3 = next(k for k, c in enumerate(cells) if c.source.startswith("## 3. CatBoost"))
cells[i3] = nbf.v4.new_markdown_cell("## 3. LightGBM on the long-window features")
head, rest = gb_cell.split("RUNS = (", 1)
_, tail = rest.split("is3d = lambda", 1)
cells[i3 + 1] = nbf.v4.new_code_cell(head + 'RUNS = (("GBL", {}, (0, 1, 2, 3, 4), None, "one_foot"),\n'
                                     '        ("GBLm", {}, (0, 1, 2), None, "mirror"),\n'
                                     '        ("GBL3", dict(n_estimators=1500, learning_rate=0.012), (0, 1, 2), None, "one_foot"),\n'
                                     '        ("GBLx", {}, (0, 1, 2), "x", "one_foot"))\n'
                                     "is3d = lambda" + tail.replace("\n\n\ndef impute(", '\nSUBSETS["x"] = (KCOLS + [c for c in GCOLS if c not in set(KCOLS)], GCOLS + [c for c in KCOLS if c not in set(GCOLS)])   '
                                                                    '# cross-branch: each branch also sees the other player\n\n\ndef impute(', 1))
notebook(cells, "q4_last8_longgb.ipynb", gpu=False)

# =============================================================================================== q4_stack2
# Step 5b: the combiner, not the members, is the bottleneck (v27 74 models .7700 > v29 80 models .7672 > v30 98 models .7659).
# Experiments on the same folds: family-averaged stacking (one geometric-mean member per model family), PCA-reduced stacking,
# nested top-k selection, a nonlinear stacker, and GBS = LightGBM on G6's geometry + the strong members' out-of-fold
# log-probabilities as extra features. CPU, ~20 minutes. Writes submission_*.csv for the best candidates.
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))
md(r"""
# Q4 · Step 5b — the combiner: family-averaged, reduced and nonlinear stacks, and geometry + member predictions in one GBM

Stacking every model with one regularised logistic regression got **worse as members were added** (74 models: CV 0.7700; 80: 0.7672;
98: 0.7659) — the members are near-duplicates and the stacker spreads weight over noise. This notebook keeps the folds and the
loader of step 5 and tries combiners that respect the structure: **family averaging** (one member per model family, the geometric
mean of its models), **PCA-reduced** log-probabilities, **nested top-k** selection (ranked inside each fold), a small **nonlinear
stacker** (LightGBM on the log-probabilities), and **GBS**: LightGBM on G6's 3D-geometry features with the strongest members'
out-of-fold log-probabilities appended as features, so that one model can learn interactions between the geometry and the video /
sequence models. Inputs: the same as step 5 plus the G6 feature inputs (q4_extract, q4_pose, q4_last8, q4_j3d_grid, q4_ball_axis).
""")
cells.append(copy.deepcopy(stack_cells[1]))                       # step 5's loader: C, folds, M = {name: (kick, keeper)}, GUESS
code(r"""
import warnings, time, sys, subprocess
from sklearn.decomposition import PCA
warnings.filterwarnings("ignore")
try:
    import lightgbm as lgb
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm"], check=True)
    import lightgbm as lgb
MEMBERS = M                                                  # the members (G6's cells below reuse the name M)
names = list(M)
SHORT = {n.split()[0]: n for n in names}
V27 = ("A B1 B1b B2 D D2 D3 D4 D5 D6 E F F2 F2m F3 G Gm G2 G2m H H2 J J3d J3dp G3 G3m J3d6 J3dp6 J3km J3dh J3dph J3dt J3dtp K3d K3dp "
       "G4 G4m L2 L1 N5 G5 L3 LG LG1 LK LK1 L4 LG2 LK2 J3ds1 J3ds3 LN LN1 LNK LSN G6 G6m G7 G7m L3r L3c L3b L3rc LG1r LG1c LG1b "
       "LG1rc LK1r LK1c LK1b LK1rc G8 G8n G10").split()          # the 74 members of the submitted stack (version 27)
MEM27 = [SHORT[s] for s in V27 if s in SHORT]
print(f"{len(names)} models loaded, {len(MEM27)} of version 27's 74 present")
SRC = C["source_id"].values
LOGP = lambda p: np.log(p + 1e-4)


def evaluate(pk, pg, idx=P):
    ak, ag = (pk[idx].argmax(1) == yk[idx]).mean(), (pg[idx].argmax(1) == yg[idx]).mean()
    return dict(kick=ak, keeper=ag, score=0.7 * ak + 0.3 * ag)


def full3(model, X):
    p = np.zeros((len(X), 3))
    p[:, model.classes_.astype(int)] = model.predict_proba(X)
    return p


def src_center(v, shrink=5.0):
    out = v.copy()
    for s in np.unique(SRC):
        m = SRC == s
        out[m] = v[m] - v[m].mean(0, keepdims=True) * (m.sum() / (m.sum() + shrink))
    return out


def cv_lr(X, y, C_reg):
    # out-of-fold probabilities on the public clips, full-fit probabilities on the private ones
    p = np.zeros((N, 3))
    for tr, va in FOLDS:
        p[va] = full3(LogisticRegression(C=C_reg, max_iter=3000).fit(X[tr], y[tr].astype(int)), X[va])
    p[Q] = full3(LogisticRegression(C=C_reg, max_iter=3000).fit(X[P], y[P].astype(int)), X[Q])
    return p


def design(probs, k, src=False, amb=False):
    # probs: list of (N, 3) arrays for target k; the step-5 design: log-probabilities (+ src-centred left/right log-odds, + ambiguity)
    parts = [LOGP(p) for p in probs]
    d = np.stack([LOGP(p[:, 0]) - LOGP(p[:, 2]) for p in probs], 1)
    if amb:
        parts += [np.abs(d), np.stack([np.maximum(p[:, 0], p[:, 2]) for p in probs], 1)]
    if src:
        parts += [src_center(d)]
    return np.concatenate(parts + [foot[:, None]], 1)


def stack_of(probs_k, probs_g, C_reg, src=False, amb=False):
    return cv_lr(design(probs_k, 0, src, amb), yk, C_reg), cv_lr(design(probs_g, 1, src, amb), yg, C_reg)


RESULTS = {}


def report(name, pk, pg, keep=True):
    e = evaluate(pk, pg)
    folds = [evaluate(pk, pg, va)["score"] for _, va in FOLDS]
    print(f"{name:70s} kick {e['kick']:.4f} keeper {e['keeper']:.4f} score {e['score']:.4f} | folds {' '.join(f'{f:.3f}' for f in folds)}", flush=True)
    if keep:
        RESULTS[name] = (e["score"], pk, pg)
    return e


# ---- reference: step 5's chosen stack on version 27's members (should read 0.7700)
for mem, tag in ((MEM27, "v27 members"), (names, "all members")):
    pk, pg = stack_of([M[n][0] for n in mem], [M[n][1] for n in mem], 0.005, src=True)
    report(f"REF stack+src C=0.005, {tag} ({len(mem)})", pk, pg)
""")

md(r"""
## 1. Family averaging: one member per model family
""")
code(r"""
def family(short):
    s = short
    if s in ("B1", "B1b", "B2"):
        return "vjepa"
    if s in ("D", "D2", "D3", "D4", "D5", "D6", "E"):
        return "videomae"
    if s in ("F", "F2", "F2m", "F3", "J"):
        return "skeleton"
    if s in ("G", "Gm", "G2", "G2m"):
        return "geo2d"
    if s in ("H", "H2"):
        return "dino"
    if s.startswith("J3d") or s == "J3km":
        return "j3d_gru"
    if s.startswith("K3d"):
        return "k3d_gru"
    if s.startswith("LK") or s == "LNK":
        return "lin_keeper"
    if s.startswith(("L", "LG", "LN", "LS")):
        return "lin_kicker"
    if s in ("A",):
        return "pose_gbm"
    if s == "Ball":
        return "ball"
    return "geo3d"                                            # G3..G14, N5, G5, GL/GX/GB*, GBL*


def fam_probs(mem, k):
    # geometric mean of the probabilities within each family (renormalised); returns {family: (N, 3)}, families in a fixed order
    out = {}
    for n in mem:
        out.setdefault(family(n.split()[0]), []).append(LOGP(M[n][k]))
    res = {}
    for f in sorted(out):
        lp = np.mean(out[f], 0)
        p = np.exp(lp)
        res[f] = p / p.sum(1, keepdims=True)
    return res


for mem, tag in ((MEM27, "v27"), (names, "all")):
    FK, FG = fam_probs(mem, 0), fam_probs(mem, 1)
    print(f"{tag}: {len(FK)} families: " + ", ".join(f"{f}({sum(family(n.split()[0]) == f for n in mem)})" for f in FK))
    for f in FK:                                              # each family average alone
        report(f"  family {f} alone ({tag})", FK[f], FG[f], keep=False)
    for C_reg in (0.02, 0.05, 0.1, 0.3, 1.0):
        pk, pg = stack_of(list(FK.values()), list(FG.values()), C_reg)
        report(f"FAM stack, {tag}, C={C_reg}", pk, pg)
        pk, pg = stack_of(list(FK.values()), list(FG.values()), C_reg, src=True)
        report(f"FAM stack+src, {tag}, C={C_reg}", pk, pg)
    pk, pg = stack_of(list(FK.values()), list(FG.values()), 0.1, src=True, amb=True)
    report(f"FAM stack+amb+src, {tag}, C=0.1", pk, pg)
    # family averages AND the raw members together (the stacker can still pick a single model)
    pk, pg = stack_of(list(FK.values()) + [M[n][0] for n in mem], list(FG.values()) + [M[n][1] for n in mem], 0.005, src=True)
    report(f"FAM+members stack+src, {tag}, C=0.005", pk, pg)
""")

md(r"""
## 2. PCA-reduced and nested top-k stacks, and a nonlinear stacker
""")
code(r"""
def pca_stack(mem, n_comp, C_reg):
    out = []
    for k, y in ((0, yk), (1, yg)):
        X = np.concatenate([LOGP(M[n][k]) for n in mem], 1)
        p = np.zeros((N, 3))
        for tr, va in FOLDS:
            pca = PCA(n_components=n_comp, random_state=0).fit(X[tr])
            Z = np.concatenate([pca.transform(X), foot[:, None]], 1)
            p[va] = full3(LogisticRegression(C=C_reg, max_iter=3000).fit(Z[tr], y[tr].astype(int)), Z[va])
        pca = PCA(n_components=n_comp, random_state=0).fit(X[P])
        Z = np.concatenate([pca.transform(X), foot[:, None]], 1)
        p[Q] = full3(LogisticRegression(C=C_reg, max_iter=3000).fit(Z[P], y[P].astype(int)), Z[Q])
        out.append(p)
    return tuple(out)


for n_comp in (5, 10, 20, 40):
    for C_reg in (0.1, 1.0):
        pk, pg = pca_stack(MEM27, n_comp, C_reg)
        report(f"PCA stack, v27, {n_comp} components, C={C_reg}", pk, pg)


def nested_topk(mem, k_top, C_reg, src=True):
    # inside each outer fold the members are ranked by their accuracy on the other four folds (no outer-fold labels used)
    out = []
    for k, y in ((0, yk), (1, yg)):
        p = np.zeros((N, 3))
        for tr, va in FOLDS:
            acc = {n: (M[n][k][tr].argmax(1) == y[tr]).mean() for n in mem}
            top = sorted(mem, key=lambda n: -acc[n])[:k_top]
            X = design([M[n][k] for n in top], k, src)
            p[va] = full3(LogisticRegression(C=C_reg, max_iter=3000).fit(X[tr], y[tr].astype(int)), X[va])
        acc = {n: (M[n][k][P].argmax(1) == y[P]).mean() for n in mem}
        top = sorted(mem, key=lambda n: -acc[n])[:k_top]
        X = design([M[n][k] for n in top], k, src)
        p[Q] = full3(LogisticRegression(C=C_reg, max_iter=3000).fit(X[P], y[P].astype(int)), X[Q])
        out.append(p)
    return tuple(out)


for k_top in (8, 15, 25, 40):
    for C_reg in (0.01, 0.05):
        pk, pg = nested_topk(names, k_top, C_reg)
        report(f"nested top-{k_top} stack+src, all members, C={C_reg}", pk, pg)


def nested_topk_mean(mem, k_top):
    # no stacker at all: the geometric mean of the k best members (ranked inside each fold)
    out = []
    for k, y in ((0, yk), (1, yg)):
        p = np.zeros((N, 3))
        for tr, va in FOLDS:
            acc = {n: (M[n][k][tr].argmax(1) == y[tr]).mean() for n in mem}
            top = sorted(mem, key=lambda n: -acc[n])[:k_top]
            lp = np.mean([LOGP(M[n][k]) for n in top], 0)
            p[va] = np.exp(lp[va]) / np.exp(lp[va]).sum(1, keepdims=True)
        acc = {n: (M[n][k][P].argmax(1) == y[P]).mean() for n in mem}
        top = sorted(mem, key=lambda n: -acc[n])[:k_top]
        lp = np.mean([LOGP(M[n][k]) for n in top], 0)
        p[Q] = np.exp(lp[Q]) / np.exp(lp[Q]).sum(1, keepdims=True)
        out.append(p)
    return tuple(out)


for k_top in (3, 5, 10, 20):
    pk, pg = nested_topk_mean(names, k_top)
    report(f"nested top-{k_top} geometric mean (no stacker)", pk, pg)


def gbm_stack(mem, seeds=(0, 1, 2)):
    # a small LightGBM on the log-probabilities + foot: can it use interactions the linear stacker cannot?
    out = []
    for k, y in ((0, yk), (1, yg)):
        X = design([M[n][k] for n in mem], k, src=True)
        p = np.zeros((N, 3))
        fit = lambda tr, te: np.mean([full3(lgb.LGBMClassifier(n_estimators=300, learning_rate=0.02, num_leaves=7, min_child_samples=30,
                                                               colsample_bytree=0.3, subsample=0.8, subsample_freq=1, reg_lambda=10.0,
                                                               random_state=s, verbose=-1, n_jobs=4).fit(X[tr], y[tr].astype(int)), X[te])
                                      for s in seeds], 0)
        for tr, va in FOLDS:
            p[va] = fit(tr, va)
        p[Q] = fit(P, Q)
        out.append(p)
    return tuple(out)


pk, pg = gbm_stack(MEM27)
report("LightGBM stacker on v27 members' log-probs + src", pk, pg)
FK, FG = fam_probs(MEM27, 0), fam_probs(MEM27, 1)
pk, pg = gbm_stack(MEM27)
best = max(RESULTS, key=lambda n: RESULTS[n][0])
print(f"\nbest so far: {best} -> {RESULTS[best][0]:.4f} (reference 0.7700)")
""")

# ---- GBS: G6's features + member log-probabilities, one LightGBM
i_start = next(k for k, c in enumerate(g6) if c.source.startswith("## 1."))
i_end = next(k for k, c in enumerate(g6) if c.source.startswith("## 3. CatBoost"))
md(r"""
## 3. GBS — G6's 3D geometry and the members' out-of-fold predictions in one LightGBM

The cells below are G6's feature construction (step 10f), unchanged. Then the out-of-fold (public) / full-fit (private)
log-probabilities of a few strong, diverse members — flipped into the one-kicking-foot orientation like the labels — join the
feature matrix, and LightGBM (step 10k's setting) is trained on geometry + predictions together.
""")
cells.append(copy.deepcopy(g6[1]))                              # G6's setup: C, folds, labels, UNI/FLIP, quality flags
for c in g6[i_start:i_end]:
    cc = copy.deepcopy(c)
    if cc.cell_type == "markdown":
        cc.source = cc.source.replace("## ", "### G6 · ")
    cells.append(cc)
code(r"""
BASE = dict(n_estimators=600, learning_rate=0.03, num_leaves=15, colsample_bytree=0.3, subsample=0.8, subsample_freq=1,
            min_child_samples=20, reg_lambda=5.0, verbose=-1, n_jobs=4)
EXTRA_SETS = {"GBS": ["D6", "J3d6", "L3", "F", "B2", "G2", "K3d", "LK1", "D4", "J3dt"],
              "GBSall": [s for s in V27 if s in SHORT]}


def member_features(shorts):
    # each member's log-probabilities for both targets, in the one-kicking-foot orientation (left/right swapped where UNI)
    cols, data = [], {}
    for s in shorts:
        n = SHORT.get(s)
        if n is None:
            continue
        for k, tgt in ((0, "k"), (1, "g")):
            p = MEMBERS[n][k]
            pu = np.where(UNI[:, None], p[:, FLIP], p)
            for j, cls in enumerate("lmr"):
                cols.append(f"m_{s}_{tgt}{cls}")
                data[cols[-1]] = LOGP(pu[:, j]).astype(np.float32)
    return pd.DataFrame(data, index=FU.index), cols


def impute(Xtr, Xte):
    med = Xtr.median()
    return Xtr.fillna(med).fillna(0.0).values, Xte.fillna(med).fillna(0.0).values


def fit3(model, Xtr, y, Xte):
    model.fit(Xtr, y.astype(int))
    p = np.zeros((len(Xte), 3))
    p[:, np.asarray(model.classes_).astype(int)] = model.predict_proba(Xte)
    return p


def fold_gbs(F, tr, te, kcols, gcols, seeds=(0, 1, 2)):
    out = []
    for use_cols, y in ((kcols, YKU), (gcols, YGU)):
        Xtr, Xte = impute(F.iloc[tr][use_cols], F.iloc[te][use_cols])
        p = np.mean([fit3(lgb.LGBMClassifier(random_state=s, **BASE), Xtr, y[tr], Xte) for s in seeds], 0)
        back = UNI[te]
        p[back] = p[back][:, FLIP]
        out.append(p)
    return out


use = set(TODO)
trp, tq = np.array([i for i in P if i in use]), np.array([i for i in Q if i in use])
for name, shorts in EXTRA_SETS.items():
    MF, mcols = member_features(shorts)
    F = pd.concat([FU, MF], axis=1)
    for variant, kc, gc in ((name, KCOLS + mcols, GCOLS + mcols), (name + "_only", KBASIC + mcols, GBASIC + mcols)):
        PK, PG = np.zeros((N, 3)), np.zeros((N, 3))
        t0 = time.time()
        for f, (tr, va) in enumerate(FOLDS):
            tr, va = np.array([i for i in tr if i in use]), np.array([i for i in va if i in use])
            PK[va], PG[va] = fold_gbs(F, tr, va, kc, gc)
        PK[tq], PG[tq] = fold_gbs(F, trp, tq, kc, gc)
        e = report(f"{variant}: LightGBM on {'G6 features + ' if not variant.endswith('_only') else 'basics + '}{len(mcols)} member columns", PK, PG)
        np.savez_compressed(f"{OUT}/q4_{variant.lower()}_probs.npz", clip=C["clip"].values, kick=PK, keeper=PG, quality=(QK & QG).astype(np.float32))
        print(f"   ({(time.time() - t0) / 60:.1f} min)", flush=True)
""")

md(r"""
## 4. Summary and the candidate submission files
""")
code(r"""
order = sorted(RESULTS, key=lambda n: -RESULTS[n][0])
print("\n".join(f"{RESULTS[n][0]:.4f}  {n}" for n in order[:15]))
template = pd.read_csv(find_one("submission_template.csv")) if find_one("submission_template.csv") else None


def write(name, fn):
    pk, pg = RESULTS[name][1], RESULTS[name][2]
    sub = pd.DataFrame({"clip": C["clip"].values[Q], "kick_direction": np.array(KICK)[pk[Q].argmax(1)],
                        "goalkeeper_direction": np.array(GK)[pg[Q].argmax(1)], "goal_outcome": "goal"})
    if template is not None:
        sub = template[["clip"]].merge(sub, on="clip", how="left")
        assert sub.notna().all().all() and len(sub) == len(template)
    sub.to_csv(f"{OUT}/{fn}", index=False)
    print(f"{fn}: {name} ({RESULTS[name][0]:.4f})", sub.kick_direction.value_counts().to_dict(), sub.goalkeeper_direction.value_counts().to_dict())


for i, n in enumerate(order[:5]):
    write(n, f"submission_c{i + 1}.csv")
np.savez_compressed(f"{OUT}/q4_stack2_results.npz", names=np.array(order), scores=np.array([RESULTS[n][0] for n in order]),
                    **{f"k{i}": RESULTS[n][1] for i, n in enumerate(order[:5])}, **{f"g{i}": RESULTS[n][2] for i, n in enumerate(order[:5])})
""")
notebook(cells, "q4_stack2.ipynb", gpu=False)

# =============================================================================================== q4_stack3
# Step 5c: GBS (LightGBM on G6's geometry + the members' out-of-fold log-probabilities) matched the whole stack as a single model
# (CV .7704 vs .7700, kick .7231). This notebook builds GBS variants (more seeds, source-centred member columns, all members) and
# stacks them WITH version 27's members in the step-5 logistic regression (+src), the honest way: the GBS predictions used by the
# stacker are out-of-fold. CPU, ~40 minutes. Writes submission_*.csv for the best candidates.
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))
md(r"""
# Q4 · Step 5c — GBS variants and the stack on top of them

Step 5b found one combiner that is as good as the full stack on its own: **GBS**, LightGBM on G6's 3D-geometry features with ten
strong members' out-of-fold log-probabilities appended as features (kick 0.7231, keeper 0.8808, score 0.7704). This notebook
(1) rebuilds GBS with more seeds and two variants — the member columns **source-centred** (the stack's *src* trick inside the GBM)
and **all 74 members** as columns — and (2) puts the GBS models into the step-5 stacker next to version 27's members. Every GBS
prediction on a public clip is out-of-fold, so the stacker's CV stays honest. Inputs: as step 5b.
""")
cells.append(copy.deepcopy(stack_cells[1]))                       # step 5's loader: C, folds, M = {name: (kick, keeper)}, GUESS
code(r"""
import warnings, time, sys, subprocess
warnings.filterwarnings("ignore")
try:
    import lightgbm as lgb
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm"], check=True)
    import lightgbm as lgb
MEMBERS = M                                                  # the members (G6's cells below reuse the name M)
names = list(M)
SHORT = {n.split()[0]: n for n in names}
V27 = ("A B1 B1b B2 D D2 D3 D4 D5 D6 E F F2 F2m F3 G Gm G2 G2m H H2 J J3d J3dp G3 G3m J3d6 J3dp6 J3km J3dh J3dph J3dt J3dtp K3d K3dp "
       "G4 G4m L2 L1 N5 G5 L3 LG LG1 LK LK1 L4 LG2 LK2 J3ds1 J3ds3 LN LN1 LNK LSN G6 G6m G7 G7m L3r L3c L3b L3rc LG1r LG1c LG1b "
       "LG1rc LK1r LK1c LK1b LK1rc G8 G8n G10").split()          # the 74 members of the submitted stack (version 27)
MEM27 = [SHORT[s] for s in V27 if s in SHORT]
print(f"{len(names)} models loaded, {len(MEM27)} of version 27's 74 present")
SRC = C["source_id"].values
LOGP = lambda p: np.log(p + 1e-4)


def evaluate(pk, pg, idx=P):
    ak, ag = (pk[idx].argmax(1) == yk[idx]).mean(), (pg[idx].argmax(1) == yg[idx]).mean()
    return dict(kick=ak, keeper=ag, score=0.7 * ak + 0.3 * ag)


def full3(model, X):
    p = np.zeros((len(X), 3))
    p[:, model.classes_.astype(int)] = model.predict_proba(X)
    return p


def src_center(v, shrink=5.0):
    out = v.copy()
    for s in np.unique(SRC):
        m = SRC == s
        out[m] = v[m] - v[m].mean(0, keepdims=True) * (m.sum() / (m.sum() + shrink))
    return out


def cv_lr(X, y, C_reg):
    p = np.zeros((N, 3))
    for tr, va in FOLDS:
        p[va] = full3(LogisticRegression(C=C_reg, max_iter=3000).fit(X[tr], y[tr].astype(int)), X[va])
    p[Q] = full3(LogisticRegression(C=C_reg, max_iter=3000).fit(X[P], y[P].astype(int)), X[Q])
    return p


def design(probs, k, src=False, amb=False):
    parts = [LOGP(p) for p in probs]
    d = np.stack([LOGP(p[:, 0]) - LOGP(p[:, 2]) for p in probs], 1)
    if amb:
        parts += [np.abs(d), np.stack([np.maximum(p[:, 0], p[:, 2]) for p in probs], 1)]
    if src:
        parts += [src_center(d)]
    return np.concatenate(parts + [foot[:, None]], 1)


def stack_of(probs_k, probs_g, C_reg, src=False, amb=False):
    return cv_lr(design(probs_k, 0, src, amb), yk, C_reg), cv_lr(design(probs_g, 1, src, amb), yg, C_reg)


RESULTS = {}


def report(name, pk, pg, keep=True):
    e = evaluate(pk, pg)
    folds = [evaluate(pk, pg, va)["score"] for _, va in FOLDS]
    print(f"{name:72s} kick {e['kick']:.4f} keeper {e['keeper']:.4f} score {e['score']:.4f} | folds {' '.join(f'{f:.3f}' for f in folds)}", flush=True)
    if keep:
        RESULTS[name] = (e["score"], pk, pg)
    return e


pk, pg = stack_of([M[n][0] for n in MEM27], [M[n][1] for n in MEM27], 0.005, src=True)
report("REF stack+src C=0.005, v27 members (74)", pk, pg)
""")

i_start = next(k for k, c in enumerate(g6) if c.source.startswith("## 1."))
i_end = next(k for k, c in enumerate(g6) if c.source.startswith("## 3. CatBoost"))
md(r"""
## 1. G6's features (step 10f, unchanged)
""")
cells.append(copy.deepcopy(g6[1]))
for c in g6[i_start:i_end]:
    cc = copy.deepcopy(c)
    if cc.cell_type == "markdown":
        cc.source = cc.source.replace("## ", "### G6 · ")
    cells.append(cc)

md(r"""
## 2. GBS variants
""")
code(r"""
BASE = dict(n_estimators=600, learning_rate=0.03, num_leaves=15, colsample_bytree=0.3, subsample=0.8, subsample_freq=1,
            min_child_samples=20, reg_lambda=5.0, verbose=-1, n_jobs=4)
TEN = ["D6", "J3d6", "L3", "F", "B2", "G2", "K3d", "LK1", "D4", "J3dt"]
ALL = [s for s in V27 if s in SHORT]


def member_features(shorts, src=False):
    # each member's log-probabilities for both targets in the one-kicking-foot orientation; src=True adds the member's
    # left/right log-odds centred on the clip's source video (label-free, like the stacker's src family)
    cols, data = [], {}
    for s in shorts:
        n = SHORT.get(s)
        if n is None:
            continue
        for k, tgt in ((0, "k"), (1, "g")):
            p = MEMBERS[n][k]
            pu = np.where(UNI[:, None], p[:, FLIP], p)
            for j, cls in enumerate("lmr"):
                cols.append(f"m_{s}_{tgt}{cls}")
                data[cols[-1]] = LOGP(pu[:, j]).astype(np.float32)
            if src:
                d = LOGP(p[:, 0]) - LOGP(p[:, 2])             # clip orientation: a source's camera / look bias cancels
                dc = src_center(d[:, None])[:, 0]
                dc = np.where(UNI, -dc, dc)                   # into the one-kicking-foot orientation
                cols.append(f"m_{s}_{tgt}src")
                data[cols[-1]] = dc.astype(np.float32)
    return pd.DataFrame(data, index=FU.index), cols


def impute(Xtr, Xte):
    med = Xtr.median()
    return Xtr.fillna(med).fillna(0.0).values, Xte.fillna(med).fillna(0.0).values


def fit3(model, Xtr, y, Xte):
    model.fit(Xtr, y.astype(int))
    p = np.zeros((len(Xte), 3))
    p[:, np.asarray(model.classes_).astype(int)] = model.predict_proba(Xte)
    return p


def fold_gbs(F, tr, te, kcols, gcols, seeds, params):
    out = []
    for use_cols, y in ((kcols, YKU), (gcols, YGU)):
        Xtr, Xte = impute(F.iloc[tr][use_cols], F.iloc[te][use_cols])
        p = np.mean([fit3(lgb.LGBMClassifier(random_state=s, **{**BASE, **params}), Xtr, y[tr], Xte) for s in seeds], 0)
        back = UNI[te]
        p[back] = p[back][:, FLIP]
        out.append(p)
    return out


use = set(TODO)
trp, tq = np.array([i for i in P if i in use]), np.array([i for i in Q if i in use])
GBS = {}
RUNS = (("GBS5", TEN, False, (0, 1, 2, 3, 4), {}),                                   # step 5b's GBS, five seeds
        ("GBSs", TEN, True, (0, 1, 2, 3, 4), {}),                                    # + source-centred member log-odds
        ("GBSa", ALL, False, (0, 1, 2), {}),                                         # all 74 members as columns
        ("GBSas", ALL, True, (0, 1, 2), {}),
        ("GBSsl", TEN, True, (0, 1, 2), dict(n_estimators=1500, learning_rate=0.012)))   # slower learning
for name, shorts, src, seeds, params in RUNS:
    MF, mcols = member_features(shorts, src)
    F = pd.concat([FU, MF], axis=1)
    kc, gc = KCOLS + mcols, GCOLS + mcols
    PK, PG = np.zeros((N, 3)), np.zeros((N, 3))
    t0 = time.time()
    for f, (tr, va) in enumerate(FOLDS):
        tr, va = np.array([i for i in tr if i in use]), np.array([i for i in va if i in use])
        PK[va], PG[va] = fold_gbs(F, tr, va, kc, gc, seeds, params)
    PK[tq], PG[tq] = fold_gbs(F, trp, tq, kc, gc, seeds, params)
    GBS[name] = (PK, PG)
    report(f"{name}: LightGBM on G6 features + {len(mcols)} member columns ({len(seeds)} seeds)", PK, PG)
    print(f"   ({(time.time() - t0) / 60:.1f} min)", flush=True)
    np.savez_compressed(f"{OUT}/q4_{name.lower()}_probs.npz", clip=C["clip"].values, kick=PK, keeper=PG, quality=(QK & QG).astype(np.float32))
pk = np.exp(np.mean([LOGP(GBS[n][0]) for n in GBS], 0)); pk /= pk.sum(1, keepdims=True)
pg = np.exp(np.mean([LOGP(GBS[n][1]) for n in GBS], 0)); pg /= pg.sum(1, keepdims=True)
report("geometric mean of the GBS variants", pk, pg)
""")

md(r"""
## 3. The stack with the GBS models as members
""")
code(r"""
base_k, base_g = [MEMBERS[n][0] for n in MEM27], [MEMBERS[n][1] for n in MEM27]
for added in (["GBS5"], ["GBSs"], ["GBSa"], ["GBS5", "GBSs", "GBSa", "GBSas", "GBSsl"]):
    extra_k, extra_g = [GBS[n][0] for n in added], [GBS[n][1] for n in added]
    for C_reg in (0.005, 0.01, 0.02):
        pk, pg = stack_of(base_k + extra_k, base_g + extra_g, C_reg, src=True)
        report(f"stack+src C={C_reg}: v27 members + {'+'.join(added)}", pk, pg)
    pk, pg = stack_of(base_k + extra_k, base_g + extra_g, 0.005, src=True, amb=True)
    report(f"stack+amb+src C=0.005: v27 members + {'+'.join(added)}", pk, pg)
# small stacks: the GBS models with a handful of strong, different members
small = [SHORT[s] for s in ("D6", "J3d6", "L3", "F", "G6", "K3d", "D4") if s in SHORT]
for C_reg in (0.02, 0.05, 0.1, 0.3):
    pk, pg = stack_of([GBS[n][0] for n in GBS] + [MEMBERS[n][0] for n in small], [GBS[n][1] for n in GBS] + [MEMBERS[n][1] for n in small], C_reg, src=True)
    report(f"small stack+src C={C_reg}: 5 GBS + D6 J3d6 L3 F G6 K3d D4", pk, pg)
""")

md(r"""
## 4. Summary and the candidate submission files
""")
code(r"""
order = sorted(RESULTS, key=lambda n: -RESULTS[n][0])
print("\n".join(f"{RESULTS[n][0]:.4f}  {n}" for n in order[:15]))
template = pd.read_csv(find_one("submission_template.csv")) if find_one("submission_template.csv") else None


def write(name, fn):
    pk, pg = RESULTS[name][1], RESULTS[name][2]
    sub = pd.DataFrame({"clip": C["clip"].values[Q], "kick_direction": np.array(KICK)[pk[Q].argmax(1)],
                        "goalkeeper_direction": np.array(GK)[pg[Q].argmax(1)], "goal_outcome": "goal"})
    if template is not None:
        sub = template[["clip"]].merge(sub, on="clip", how="left")
        assert sub.notna().all().all() and len(sub) == len(template)
    sub.to_csv(f"{OUT}/{fn}", index=False)
    print(f"{fn}: {name} ({RESULTS[name][0]:.4f})", sub.kick_direction.value_counts().to_dict(), sub.goalkeeper_direction.value_counts().to_dict())


for i, n in enumerate(order[:5]):
    write(n, f"submission_c{i + 1}.csv")
np.savez_compressed(f"{OUT}/q4_stack3_results.npz", names=np.array(order), scores=np.array([RESULTS[n][0] for n in order]),
                    **{f"k{i}": RESULTS[n][1] for i, n in enumerate(order[:5])}, **{f"g{i}": RESULTS[n][2] for i, n in enumerate(order[:5])})
""")
notebook(cells, "q4_stack3.ipynb", gpu=False)
stack3_cells = copy.deepcopy(cells)

# =============================================================================================== q4_stack4
# Step 5d: the members' public predictions are out-of-fold (models trained on 4/5 of the public clips) while their private
# predictions come from full fits — a train/test shift for anything stacked on them, which a GBM (GBS) may feel more than the
# logistic stacker. (1) Measure the shift per member; (2) GBS on shift-robust member columns (ranks); (3) quantile-map the
# private member log-odds onto the out-of-fold distribution before the logistic stack and before GBS (label-free; CV unchanged
# by construction, judged on the leaderboard). CPU, ~20 minutes.
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))
md(r"""
# Q4 · Step 5d — the out-of-fold / full-fit shift of the members, and shift-robust stacking

Every stacked model is trained on the members' **out-of-fold** predictions of the public clips but applied to their **full-fit**
predictions of the private clips (models that saw all 1,300 public clips). Cross-validation cannot see this shift. GBS (step 5b)
equals the logistic stack in CV (0.7704 vs 0.7700) but scored 0.768 vs 0.784 on the public leaderboard — a gradient-boosted
stacker is more sensitive to such a shift than a regularised linear one. This notebook measures the shift per member (how much
more confident the full-fit predictions are), then (a) rebuilds GBS on **rank-transformed** member columns, which are invariant
to monotone calibration changes, and (b) **quantile-maps** each member's private left/right log-odds onto its out-of-fold
distribution before stacking — a label-free correction that leaves the CV untouched and is judged on the leaderboard.
""")
cells.append(copy.deepcopy(stack_cells[1]))
code(r"""
import warnings, time, sys, subprocess
from scipy.stats import rankdata
warnings.filterwarnings("ignore")
try:
    import lightgbm as lgb
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm"], check=True)
    import lightgbm as lgb
MEMBERS = M
names = list(M)
SHORT = {n.split()[0]: n for n in names}
V27 = ("A B1 B1b B2 D D2 D3 D4 D5 D6 E F F2 F2m F3 G Gm G2 G2m H H2 J J3d J3dp G3 G3m J3d6 J3dp6 J3km J3dh J3dph J3dt J3dtp K3d K3dp "
       "G4 G4m L2 L1 N5 G5 L3 LG LG1 LK LK1 L4 LG2 LK2 J3ds1 J3ds3 LN LN1 LNK LSN G6 G6m G7 G7m L3r L3c L3b L3rc LG1r LG1c LG1b "
       "LG1rc LK1r LK1c LK1b LK1rc G8 G8n G10").split()
MEM27 = [SHORT[s] for s in V27 if s in SHORT]
SRC = C["source_id"].values
LOGP = lambda p: np.log(p + 1e-4)
TEN = ["D6", "J3d6", "L3", "F", "B2", "G2", "K3d", "LK1", "D4", "J3dt"]


def evaluate(pk, pg, idx=P):
    ak, ag = (pk[idx].argmax(1) == yk[idx]).mean(), (pg[idx].argmax(1) == yg[idx]).mean()
    return dict(kick=ak, keeper=ag, score=0.7 * ak + 0.3 * ag)


def full3(model, X):
    p = np.zeros((len(X), 3))
    p[:, model.classes_.astype(int)] = model.predict_proba(X)
    return p


def src_center(v, shrink=5.0):
    out = v.copy()
    for s in np.unique(SRC):
        m = SRC == s
        out[m] = v[m] - v[m].mean(0, keepdims=True) * (m.sum() / (m.sum() + shrink))
    return out


# ---- 1. the shift: confidence of the out-of-fold (public) vs full-fit (private) predictions, per member and target
rows = []
for n in MEM27:
    for k, tgt in ((0, "kick"), (1, "keeper")):
        p = MEMBERS[n][k]
        lo = np.abs(LOGP(p[:, 0]) - LOGP(p[:, 2]))
        rows.append(dict(member=n.split()[0], target=tgt, conf_public=p[P].max(1).mean(), conf_private=p[Q].max(1).mean(),
                         logodds_public=lo[P].mean(), logodds_private=lo[Q].mean(),
                         middle_public=(p[P].argmax(1) == 1).mean(), middle_private=(p[Q].argmax(1) == 1).mean()))
SHIFT = pd.DataFrame(rows)
SHIFT["conf_ratio"] = SHIFT.conf_private / SHIFT.conf_public
SHIFT["logodds_ratio"] = SHIFT.logodds_private / SHIFT.logodds_public
print("full-fit (private) vs out-of-fold (public) confidence, per member — ratio > 1 = more confident on the private clips")
print(SHIFT.groupby("target")[["conf_ratio", "logodds_ratio"]].describe().round(3).to_string())
print("\nlargest shifts (kick):")
print(SHIFT[SHIFT.target == "kick"].sort_values("logodds_ratio", ascending=False).head(12)[["member", "conf_public", "conf_private", "logodds_ratio", "middle_public", "middle_private"]].round(3).to_string(index=False))
print("\nthe ten GBS members (kick):")
print(SHIFT[(SHIFT.target == "kick") & SHIFT.member.isin(TEN)][["member", "conf_public", "conf_private", "logodds_ratio"]].round(3).to_string(index=False))
""")

md(r"""
## 2. Quantile mapping of the private member predictions onto the out-of-fold distribution
""")
code(r"""
def qmap(v, src_idx, dst_idx):
    # map the values at src_idx onto the empirical distribution of the values at dst_idx (rank -> quantile -> value)
    out = v.copy()
    ref = np.sort(v[dst_idx])
    r = rankdata(v[src_idx]) / (len(src_idx) + 1)
    out[src_idx] = np.interp(r, np.linspace(0, 1, len(ref) + 2)[1:-1], ref)
    return out


def mapped_member(p):
    # left/right log-odds and the middle log-odds of the private clips mapped onto the public out-of-fold distributions,
    # then back to probabilities (the public rows are untouched)
    lp = LOGP(p)
    a = qmap(lp[:, 0] - lp[:, 2], Q, P)                    # left - right
    b = qmap(lp[:, 1] - (lp[:, 0] + lp[:, 2]) / 2, Q, P)   # middle - mean(left, right)
    z = np.stack([b * 0 + a / 2, b, -a / 2], 1)            # logits up to a constant: left = a/2, right = -a/2, middle = b
    z = z - z.max(1, keepdims=True)
    pm = np.exp(z)
    pm /= pm.sum(1, keepdims=True)
    out = p.copy()
    out[Q] = pm[Q]
    return out


MAPPED = {n: (mapped_member(MEMBERS[n][0]), mapped_member(MEMBERS[n][1])) for n in MEM27}
# sanity: on the public rows nothing changed; on the private rows the confidence now matches the out-of-fold one
n0 = MEM27[0]
print("public rows unchanged:", np.allclose(MAPPED[n0][0][P], MEMBERS[n0][0][P], atol=0.02),
      "| private confidence before / after mapping (mean over members):",
      round(np.mean([MEMBERS[n][0][Q].max(1).mean() for n in MEM27]), 3), "/", round(np.mean([MAPPED[n][0][Q].max(1).mean() for n in MEM27]), 3),
      "| public out-of-fold:", round(np.mean([MEMBERS[n][0][P].max(1).mean() for n in MEM27]), 3))


def cv_lr(X, y, C_reg):
    p = np.zeros((N, 3))
    for tr, va in FOLDS:
        p[va] = full3(LogisticRegression(C=C_reg, max_iter=3000).fit(X[tr], y[tr].astype(int)), X[va])
    p[Q] = full3(LogisticRegression(C=C_reg, max_iter=3000).fit(X[P], y[P].astype(int)), X[Q])
    return p


def design(probs, k, src=False):
    parts = [LOGP(p) for p in probs]
    d = np.stack([LOGP(p[:, 0]) - LOGP(p[:, 2]) for p in probs], 1)
    if src:
        parts += [src_center(d)]
    return np.concatenate(parts + [foot[:, None]], 1)


RESULTS = {}


def report(name, pk, pg, keep=True):
    e = evaluate(pk, pg)
    print(f"{name:66s} kick {e['kick']:.4f} keeper {e['keeper']:.4f} score {e['score']:.4f}", flush=True)
    if keep:
        RESULTS[name] = (e["score"], pk, pg)
    return e


pk, pg = cv_lr(design([MEMBERS[n][0] for n in MEM27], 0, True), yk, 0.005), cv_lr(design([MEMBERS[n][1] for n in MEM27], 1, True), yg, 0.005)
report("REF stack+src C=0.005, v27 members (private: full-fit members)", pk, pg)
pkm, pgm = cv_lr(design([MAPPED[n][0] for n in MEM27], 0, True), yk, 0.005), cv_lr(design([MAPPED[n][1] for n in MEM27], 1, True), yg, 0.005)
report("stack+src C=0.005, v27 members, private members quantile-mapped", pkm, pgm)
agree = (pk[Q].argmax(1) == pkm[Q].argmax(1)).mean(), (pg[Q].argmax(1) == pgm[Q].argmax(1)).mean()
print(f"private predictions that change with the mapping: kick {1 - agree[0]:.1%}, keeper {1 - agree[1]:.1%}")
""")

i_start = next(k for k, c in enumerate(g6) if c.source.startswith("## 1."))
i_end = next(k for k, c in enumerate(g6) if c.source.startswith("## 3. CatBoost"))
md(r"""
## 3. GBS on shift-robust member columns (G6's features below, unchanged)
""")
cells.append(copy.deepcopy(g6[1]))
for c in g6[i_start:i_end]:
    cc = copy.deepcopy(c)
    if cc.cell_type == "markdown":
        cc.source = cc.source.replace("## ", "### G6 · ")
    cells.append(cc)
code(r"""
BASE = dict(n_estimators=600, learning_rate=0.03, num_leaves=15, colsample_bytree=0.3, subsample=0.8, subsample_freq=1,
            min_child_samples=20, reg_lambda=5.0, verbose=-1, n_jobs=4)


def member_columns(shorts, mode):
    # mode "raw": log-probabilities (step 5b); "mapped": the private rows quantile-mapped; "rank": each column rank-transformed
    # over all 2,200 clips (0..1); "sign": only the sign of the left/right log-odds and the predicted class
    cols, data = [], {}
    for s in shorts:
        n = SHORT.get(s)
        if n is None:
            continue
        for k, tgt in ((0, "k"), (1, "g")):
            p = (MAPPED if mode == "mapped" else MEMBERS)[n][k]
            pu = np.where(UNI[:, None], p[:, FLIP], p)        # one-kicking-foot orientation
            lp = LOGP(pu)
            if mode in ("raw", "mapped"):
                for j, cls in enumerate("lmr"):
                    cols.append(f"m_{s}_{tgt}{cls}"); data[cols[-1]] = lp[:, j].astype(np.float32)
            elif mode == "rank":
                for j, cls in enumerate("lmr"):
                    cols.append(f"m_{s}_{tgt}{cls}"); data[cols[-1]] = (rankdata(lp[:, j]) / N).astype(np.float32)
            else:
                cols.append(f"m_{s}_{tgt}sign"); data[cols[-1]] = np.sign(lp[:, 0] - lp[:, 2]).astype(np.float32)
                cols.append(f"m_{s}_{tgt}arg"); data[cols[-1]] = pu.argmax(1).astype(np.float32)
    return pd.DataFrame(data, index=FU.index), cols


def impute(Xtr, Xte):
    med = Xtr.median()
    return Xtr.fillna(med).fillna(0.0).values, Xte.fillna(med).fillna(0.0).values


def fit3(model, Xtr, y, Xte):
    model.fit(Xtr, y.astype(int))
    p = np.zeros((len(Xte), 3))
    p[:, np.asarray(model.classes_).astype(int)] = model.predict_proba(Xte)
    return p


def fold_gbs(F, tr, te, kcols, gcols, seeds=(0, 1, 2)):
    out = []
    for use_cols, y in ((kcols, YKU), (gcols, YGU)):
        Xtr, Xte = impute(F.iloc[tr][use_cols], F.iloc[te][use_cols])
        p = np.mean([fit3(lgb.LGBMClassifier(random_state=s, **BASE), Xtr, y[tr], Xte) for s in seeds], 0)
        back = UNI[te]
        p[back] = p[back][:, FLIP]
        out.append(p)
    return out


use = set(TODO)
trp, tq = np.array([i for i in P if i in use]), np.array([i for i in Q if i in use])
for mode in ("raw", "mapped", "rank", "sign"):
    MF, mcols = member_columns(TEN, mode)
    F = pd.concat([FU, MF], axis=1)
    kc, gc = KCOLS + mcols, GCOLS + mcols
    PK, PG = np.zeros((N, 3)), np.zeros((N, 3))
    t0 = time.time()
    for f, (tr, va) in enumerate(FOLDS):
        tr, va = np.array([i for i in tr if i in use]), np.array([i for i in va if i in use])
        PK[va], PG[va] = fold_gbs(F, tr, va, kc, gc)
    PK[tq], PG[tq] = fold_gbs(F, trp, tq, kc, gc)
    report(f"GBS-{mode}: LightGBM on G6 features + {len(mcols)} member columns", PK, PG)
    np.savez_compressed(f"{OUT}/q4_gbs{mode}_probs.npz", clip=C["clip"].values, kick=PK, keeper=PG, quality=(QK & QG).astype(np.float32))
    print(f"   ({(time.time() - t0) / 60:.1f} min)", flush=True)
""")

md(r"""
## 4. Candidate submission files
""")
code(r"""
order = sorted(RESULTS, key=lambda n: -RESULTS[n][0])
print("\n".join(f"{RESULTS[n][0]:.4f}  {n}" for n in order))
template = pd.read_csv(find_one("submission_template.csv")) if find_one("submission_template.csv") else None


def write(name, fn):
    pk, pg = RESULTS[name][1], RESULTS[name][2]
    sub = pd.DataFrame({"clip": C["clip"].values[Q], "kick_direction": np.array(KICK)[pk[Q].argmax(1)],
                        "goalkeeper_direction": np.array(GK)[pg[Q].argmax(1)], "goal_outcome": "goal"})
    if template is not None:
        sub = template[["clip"]].merge(sub, on="clip", how="left")
        assert sub.notna().all().all() and len(sub) == len(template)
    sub.to_csv(f"{OUT}/{fn}", index=False)
    print(f"{fn}: {name} ({RESULTS[name][0]:.4f})", sub.kick_direction.value_counts().to_dict(), sub.goalkeeper_direction.value_counts().to_dict())


write("stack+src C=0.005, v27 members, private members quantile-mapped", "submission_mapped.csv")
for n in order:
    if n.startswith("GBS-mapped"):
        write(n, "submission_gbs_mapped.csv")
    if n.startswith("GBS-rank"):
        write(n, "submission_gbs_rank.csv")
""")
notebook(cells, "q4_stack4.ipynb", gpu=False)

# TabPFN's current releases (6.0+, Nov 2025 on) need a one-time licence acceptance + API key to download weights; the 2.x
# releases fetch the public v2 weights from Hugging Face. Installed without dependencies so that Kaggle's torch / sklearn /
# pandas are left alone; a tiny fit proves the install (and the download) before the real runs.
TABPFN_LOADER = r"""
def _pip(*a):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *a], check=True)


def _load_tabpfn():
    for ver, extra in (("2.0.9", ["einops"]), ("2.2.1", ["einops", "pydantic-settings", "eval-type-backport"])):
        try:
            _pip("--no-deps", f"tabpfn=={ver}")
            for e in extra:
                try:
                    importlib.import_module(e.replace("-", "_"))
                except ImportError:
                    _pip(e)
            for m in [k for k in list(sys.modules) if k == "tabpfn" or k.startswith("tabpfn.")]:
                del sys.modules[m]
            from tabpfn import TabPFNClassifier
            rng = np.random.RandomState(0)
            TabPFNClassifier(n_estimators=1, device=DEV).fit(rng.randn(40, 5), np.arange(40) % 3).predict_proba(rng.randn(4, 5))
            print("tabpfn", ver, "works", flush=True)
            return TabPFNClassifier
        except Exception as e:
            print("tabpfn", ver, "failed:", repr(e)[:300], flush=True)
    raise RuntimeError("no working tabpfn release")
"""

# =============================================================================================== q4_last8_tabpfn
# Step 10m: two learners the G6 feature matrix has never been given. GBj = LightGBM where the kick model also sees the
# goalkeeper's features and the keeper model the kicker's (every model so far looks at one player). TP / TPm = TabPFN v2
# (Hollmann et al., Nature 2025), a transformer pre-trained on synthetic tabular tasks and the strongest small-data tabular
# learner on public benchmarks, on the same one-foot matrix (TP) and with mirror augmentation (TPm). GPU if available.
cells = copy.deepcopy(g6)
cells[0].source = cells[0].source.replace("# Q4 · Step 10f — G6: G4 with the goal direction measured in 3D",
                                          "# Q4 · Step 10m — GBj and TabPFN on G6's features") + r"""

**This notebook (step 10m):** the same feature matrix as G6 / GB2, with two learners it has never been given. **GBj**: step 10k's LightGBM, but the kick model also sees the goalkeeper's features and the keeper model the kicker's — every model so far reads one player, so a kicker who waits for the keeper to move, or a keeper who reads the kicker's hips, is invisible to it. **TP** / **TPm**: TabPFN v2 (Hollmann et al., *Nature* 2025), a transformer pre-trained on millions of synthetic tabular tasks that classifies a new table in one forward pass; on public small-data benchmarks it beats tuned gradient boosting, and 1,300 clips × 486 features is exactly its regime. TP uses the one-kicking-foot matrix, TPm mirror augmentation (both orientations of every training clip, mirror test-time augmentation). Same folds, same outputs as every other model: `q4_gbj_probs.npz`, `q4_tp_probs.npz`, `q4_tpm_probs.npz`.
"""
i3 = next(k for k, c in enumerate(cells) if c.source.startswith("## 3. CatBoost"))
cells[i3] = nbf.v4.new_markdown_cell("## 3. LightGBM with both players' features (GBj)")
head, rest = gb_cell.split("RUNS = (", 1)
_, tail = rest.split("is3d = lambda", 1)
old_sub = 'GBASIC + [c for c in GCOLS if is3d(c)])))}'
assert tail.count(old_sub) == 1
tail = tail.replace(old_sub, 'GBASIC + [c for c in GCOLS if is3d(c)]))),\n'
                             '           "joint": (KCOLS + [c for c in GCOLS if c not in KCOLS], GCOLS + [c for c in KCOLS if c not in GCOLS])}')
cells[i3 + 1] = nbf.v4.new_code_cell(head + 'RUNS = ()   # GBj (both players\' features, version 2): kick .6892 / keeper .8577 = worse than GB2 -> dropped\n' + "is3d = lambda" + tail)
cells.insert(i3 + 2, nbf.v4.new_markdown_cell("## 4. TabPFN v2 (TP: one kicking foot, TPm: mirror augmentation)"))
cells.insert(i3 + 3, nbf.v4.new_code_cell(r"""
import os, sys, subprocess, importlib, torch
if not os.environ.get("HF_TOKEN"):
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:
        print("no HF_TOKEN secret:", repr(e)[:120])
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("TabPFN device:", DEV, flush=True)
""" + TABPFN_LOADER + r"""
TabPFNClassifier = _load_tabpfn()
TP_RUNS = (("TP", (0, 1), 8, "one_foot"),
           ("TPm", (0,), 8, "mirror"))


def fold_tp(tr, te, seeds, n_est, mode):
    # same contract as fold_gb: one kicking foot (left-footers mirrored, predictions mirrored back) or mirror augmentation
    out = []
    for use_cols, y in zip(SUBSETS[None], (YKU, YGU) if mode == "one_foot" else (yk, yg)):
        if mode == "one_foot":
            Xtr, ytr = FU.iloc[tr][use_cols], y[tr]
            tests = [(FU.iloc[te][use_cols], UNI[te])]
        else:
            Xtr, ytr = pd.concat([FX.iloc[tr][use_cols], FM.iloc[tr][use_cols]]), np.r_[y[tr], FLIP[y[tr]]]
            tests = [(FX.iloc[te][use_cols], np.zeros(len(te), bool)), (FM.iloc[te][use_cols], np.ones(len(te), bool))]
        p = np.zeros((len(te), 3))
        for Xte, back in tests:
            Atr, Ate = impute(Xtr, Xte)
            q = np.mean([fit3(TabPFNClassifier(n_estimators=n_est, device=DEV, random_state=s, ignore_pretraining_limits=True),
                              Atr, ytr, Ate) for s in seeds], 0)
            q[back] = q[back][:, FLIP]
            p += q / len(tests)
        out.append(p)
    return out


for name, seeds, n_est, mode in TP_RUNS:
    PK, PG = np.zeros((N, 3)), np.zeros((N, 3))
    t0, folds = time.time(), []
    try:
        for f, (tr, va) in enumerate(FOLDS):
            tr, va = np.array([i for i in tr if i in use]), np.array([i for i in va if i in use])
            if len(va) == 0 or len(tr) < 8:
                continue
            PK[va], PG[va] = fold_tp(tr, va, seeds, n_est, mode)
            folds.append(((PK[va].argmax(1) == yk[va]).mean(), (PG[va].argmax(1) == yg[va]).mean()))
            print(f"  {name} fold {f}: kick {folds[-1][0]:.3f} keeper {folds[-1][1]:.3f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        PK[tq], PG[tq] = fold_tp(trp, tq, seeds, n_est, mode)
    except Exception as e:
        print(f"{name} failed: {repr(e)[:400]}", flush=True)
        continue
    ak, ag = (PK[trp].argmax(1) == yk[trp]).mean(), (PG[trp].argmax(1) == yg[trp]).mean()
    print(f"{name}: kick {ak:.4f}, keeper {ag:.4f}, score {0.7 * ak + 0.3 * ag:.4f} on {len(trp)} clips | folds kick "
          f"{' '.join(f'{a:.3f}' for a, _ in folds)}, keeper {' '.join(f'{g:.3f}' for _, g in folds)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    SUMMARY.append((name, ak, ag))
    np.savez_compressed(f"{OUT}/q4_{name.lower()}_probs.npz", clip=C["clip"].values, kick=PK, keeper=PG, quality=(QK & QG).astype(np.float32))
print("\n".join(f"{n:5s} kick {a:.4f} keeper {g:.4f} score {0.7 * a + 0.3 * g:.4f}" for n, a, g in SUMMARY))
""".strip()))
notebook(cells, "q4_last8_tabpfn.ipynb", gpu=True)

# =============================================================================================== q4_stack5
# Step 5e: TabPFN v2 as the combiner. Step 5b's GBS (LightGBM on G6's geometry + ten members' out-of-fold log-probabilities)
# matched the whole stack as one model; TabPFN is the strongest small-data tabular learner there is, so it gets the same
# inputs: TPS (geometry + ten members), TPSa (geometry + all 74 members), TPM (all members, no geometry). Then the step-5
# stacker with these as extra members. GPU (TabPFN), ~25 minutes.
cells = copy.deepcopy(stack3_cells)
cells[0] = nbf.v4.new_markdown_cell(r"""
# Q4 · Step 5e — TabPFN v2 as the combiner

Step 5b found one combiner that is as good as the full stack on its own: **GBS**, LightGBM on G6's 3D-geometry features with ten
strong members' out-of-fold log-probabilities appended as features (kick 0.7231, keeper 0.8808, score 0.7704). Here the same
inputs go to **TabPFN v2** (Hollmann et al., *Nature* 2025), a transformer pre-trained on millions of synthetic tabular tasks that
classifies a new table in one forward pass and beats tuned gradient boosting on small tables: **TPS** = geometry + ten members,
**TPSa** = geometry + all 74 members of version 27, **TPM** = the 74 members only. Every prediction on a public clip is
out-of-fold, so stacking them with version 27's members afterwards stays honest. Inputs: as step 5b.
""".strip())
i_setup = next(k for k, c in enumerate(cells) if "import lightgbm as lgb" in c.source)
cells[i_setup].source = cells[i_setup].source.replace(
    "try:\n    import lightgbm as lgb\nexcept ImportError:\n    subprocess.run([sys.executable, \"-m\", \"pip\", \"install\", \"-q\", \"lightgbm\"], check=True)\n    import lightgbm as lgb\n",
    "import os, importlib, torch\n"
    "if not os.environ.get(\"HF_TOKEN\"):\n    try:\n        from kaggle_secrets import UserSecretsClient\n        os.environ[\"HF_TOKEN\"] = UserSecretsClient().get_secret(\"HF_TOKEN\")\n    except Exception as e:\n        print(\"no HF_TOKEN secret:\", repr(e)[:120])\n"
    "DEV = \"cuda\" if torch.cuda.is_available() else \"cpu\"\nprint(\"TabPFN device:\", DEV, flush=True)\n"
    + TABPFN_LOADER + "\nTabPFNClassifier = _load_tabpfn()\n")
assert "TabPFNClassifier" in cells[i_setup].source
i_runs = next(k for k, c in enumerate(cells) if c.source.startswith("BASE = dict(n_estimators=600"))
cells[i_runs - 1] = nbf.v4.new_markdown_cell("## 2. TabPFN combiners")
runs_src = cells[i_runs].source
head, _ = runs_src.split("def fold_gbs(", 1)
head = head.replace("BASE = dict(n_estimators=600, learning_rate=0.03, num_leaves=15, colsample_bytree=0.3, subsample=0.8, subsample_freq=1,\n            min_child_samples=20, reg_lambda=5.0, verbose=-1, n_jobs=4)\n", "")
assert "BASE" not in head
cells[i_runs] = nbf.v4.new_code_cell(head + r"""
def fold_tp(F, tr, te, kcols, gcols, seeds, n_est):
    out = []
    for use_cols, y in ((kcols, YKU), (gcols, YGU)):
        Xtr, Xte = impute(F.iloc[tr][use_cols], F.iloc[te][use_cols])
        p = np.mean([fit3(TabPFNClassifier(n_estimators=n_est, device=DEV, random_state=s, ignore_pretraining_limits=True),
                          Xtr, y[tr], Xte) for s in seeds], 0)
        back = UNI[te]
        p[back] = p[back][:, FLIP]
        out.append(p)
    return out


use = set(TODO)
trp, tq = np.array([i for i in P if i in use]), np.array([i for i in Q if i in use])
TPS = {}
RUNS = (("TPS", TEN, True, (0,), 8),      # geometry + ten members (step 5b's GBS recipe)
        ("TPSa", ALL, True, (0,), 8),     # geometry + all 74 members
        ("TPM", ALL, False, (0,), 8))     # the 74 members only (+ foot), no geometry
for name, shorts, geo, seeds, n_est in RUNS:
    MF, mcols = member_features(shorts)
    if geo:
        F, kc, gc = pd.concat([FU, MF], axis=1), KCOLS + mcols, GCOLS + mcols
    else:
        F = pd.concat([FU[["foot"]], MF], axis=1)
        kc = gc = ["foot"] + mcols
    PK, PG = np.zeros((N, 3)), np.zeros((N, 3))
    t0 = time.time()
    try:
        for f, (tr, va) in enumerate(FOLDS):
            tr, va = np.array([i for i in tr if i in use]), np.array([i for i in va if i in use])
            PK[va], PG[va] = fold_tp(F, tr, va, kc, gc, seeds, n_est)
            print(f"  {name} fold {f}: kick {(PK[va].argmax(1) == yk[va]).mean():.3f} keeper {(PG[va].argmax(1) == yg[va]).mean():.3f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        PK[tq], PG[tq] = fold_tp(F, trp, tq, kc, gc, seeds, n_est)
    except Exception as e:
        print(f"{name} failed: {repr(e)[:400]}", flush=True)
        continue
    TPS[name] = (PK, PG)
    report(f"{name}: TabPFN on {len(kc)} kick / {len(gc)} keeper columns ({len(mcols)} member columns)", PK, PG)
    print(f"   ({(time.time() - t0) / 60:.1f} min)", flush=True)
    np.savez_compressed(f"{OUT}/q4_{name.lower()}_probs.npz", clip=C["clip"].values, kick=PK, keeper=PG, quality=(QK & QG).astype(np.float32))
if len(TPS) > 1:
    pk = np.exp(np.mean([LOGP(TPS[n][0]) for n in TPS], 0)); pk /= pk.sum(1, keepdims=True)
    pg = np.exp(np.mean([LOGP(TPS[n][1]) for n in TPS], 0)); pg /= pg.sum(1, keepdims=True)
    report("geometric mean of the TabPFN combiners", pk, pg)
""".strip())
i_stack = next(k for k, c in enumerate(cells) if c.source.startswith("base_k, base_g"))
cells[i_stack - 1] = nbf.v4.new_markdown_cell("## 3. The stack with the TabPFN combiners as members")
cells[i_stack] = nbf.v4.new_code_cell(r"""
base_k, base_g = [MEMBERS[n][0] for n in MEM27], [MEMBERS[n][1] for n in MEM27]
for added in ([n] for n in TPS):
    extra_k, extra_g = [TPS[n][0] for n in added], [TPS[n][1] for n in added]
    for C_reg in (0.005, 0.01, 0.02):
        pk, pg = stack_of(base_k + extra_k, base_g + extra_g, C_reg, src=True)
        report(f"stack+src C={C_reg}: v27 members + {'+'.join(added)}", pk, pg)
    pk, pg = stack_of(base_k + extra_k, base_g + extra_g, 0.005, src=True, amb=True)
    report(f"stack+amb+src C=0.005: v27 members + {'+'.join(added)}", pk, pg)
if len(TPS) > 1:
    added = list(TPS)
    pk, pg = stack_of(base_k + [TPS[n][0] for n in added], base_g + [TPS[n][1] for n in added], 0.005, src=True)
    report(f"stack+src C=0.005: v27 members + {'+'.join(added)}", pk, pg)
# small stacks: the TabPFN combiners with a handful of strong, different members
small = [SHORT[s] for s in ("D6", "J3d6", "L3", "F", "G6", "K3d", "D4") if s in SHORT]
for C_reg in (0.02, 0.05, 0.1, 0.3):
    pk, pg = stack_of([TPS[n][0] for n in TPS] + [MEMBERS[n][0] for n in small], [TPS[n][1] for n in TPS] + [MEMBERS[n][1] for n in small], C_reg, src=True)
    report(f"small stack+src C={C_reg}: TabPFN combiners + D6 J3d6 L3 F G6 K3d D4", pk, pg)
""".strip())
i_sum = next(k for k, c in enumerate(cells) if c.source.startswith("order = sorted(RESULTS"))
cells[i_sum].source = cells[i_sum].source.replace("q4_stack3_results.npz", "q4_stack5_results.npz")
assert "q4_stack5_results.npz" in cells[i_sum].source
notebook(cells, "q4_stack5.ipynb", gpu=True)

# =============================================================================================== q4_stack6
# Step 5f: version 27's 74 members plus the step-10m models (TP / TPm TabPFN, GBj joint-player LightGBM) in the step-5
# stacker (+src), the honest way: additions to the submitted member set, C in {0.005, 0.01, 0.02}, amb+src, small stacks.
# CPU, ~10 minutes. Writes submission_c1..c5.csv for the best candidates.
cells = [copy.deepcopy(stack3_cells[0]), copy.deepcopy(stack3_cells[1]), copy.deepcopy(stack3_cells[2])]
cells[0] = nbf.v4.new_markdown_cell(r"""
# Q4 · Step 5f — the step-10m models as stack members

Step 10m trained two kinds of model the G6 feature matrix had never been given: **TP** / **TPm** (TabPFN v2, one kicking foot /
mirror augmentation) and **GBj** (LightGBM where the kick model also sees the goalkeeper's features and the keeper model the
kicker's). This notebook adds them to version 27's 74 members in the step-5 stacker (logistic regression on the members'
log-probabilities + the source-centred left/right log-odds, C = 0.005), one at a time and together, and also tries them in a
small stack with seven strong, different members. Inputs: as step 5 plus the step-10m notebook.
""".strip())
assert "import lightgbm as lgb" in cells[2].source
cells[2].source = cells[2].source.replace(
    "try:\n    import lightgbm as lgb\nexcept ImportError:\n    subprocess.run([sys.executable, \"-m\", \"pip\", \"install\", \"-q\", \"lightgbm\"], check=True)\n    import lightgbm as lgb\n", "")
assert "lightgbm" not in cells[2].source
cells.append(nbf.v4.new_markdown_cell("## 1. Version 27's members plus the new ones"))
cells.append(nbf.v4.new_code_cell(r"""
NEW = [s for s in ("TP", "TPm", "GBj") if s in SHORT]
print("step-10m models present:", NEW)
base_k, base_g = [MEMBERS[n][0] for n in MEM27], [MEMBERS[n][1] for n in MEM27]
for s in NEW:
    report(f"{s} alone", MEMBERS[SHORT[s]][0], MEMBERS[SHORT[s]][1], keep=False)
combos = [[s] for s in NEW] + ([NEW] if len(NEW) > 1 else [])
if "TP" in NEW and "TPm" in NEW:
    combos.append(["TP", "TPm"])
for added in combos:
    extra_k, extra_g = [MEMBERS[SHORT[s]][0] for s in added], [MEMBERS[SHORT[s]][1] for s in added]
    for C_reg in (0.005, 0.01, 0.02):
        pk, pg = stack_of(base_k + extra_k, base_g + extra_g, C_reg, src=True)
        report(f"stack+src C={C_reg}: v27 members + {'+'.join(added)}", pk, pg)
    pk, pg = stack_of(base_k + extra_k, base_g + extra_g, 0.005, src=True, amb=True)
    report(f"stack+amb+src C=0.005: v27 members + {'+'.join(added)}", pk, pg)
# the new models in place of their nearest relatives (G6 / G6m / G8 / G8n / G10 read the same features)
if NEW:
    kin = [n for n in MEM27 if n.split()[0] not in ("G6", "G6m", "G8", "G8n", "G10")]
    pk, pg = stack_of([MEMBERS[n][0] for n in kin] + [MEMBERS[SHORT[s]][0] for s in NEW],
                      [MEMBERS[n][1] for n in kin] + [MEMBERS[SHORT[s]][1] for s in NEW], 0.005, src=True)
    report(f"stack+src C=0.005: v27 members with G6/G6m/G8/G8n/G10 replaced by {'+'.join(NEW)}", pk, pg)
# small stacks: the new models with a handful of strong, different members
small = [SHORT[s] for s in ("D6", "J3d6", "L3", "F", "G6", "K3d", "D4") if s in SHORT]
for C_reg in (0.02, 0.05, 0.1, 0.3):
    pk, pg = stack_of([MEMBERS[SHORT[s]][0] for s in NEW] + [MEMBERS[n][0] for n in small],
                      [MEMBERS[SHORT[s]][1] for s in NEW] + [MEMBERS[n][1] for n in small], C_reg, src=True)
    report(f"small stack+src C={C_reg}: {'+'.join(NEW)} + D6 J3d6 L3 F G6 K3d D4", pk, pg)
""".strip()))
i_sum = next(k for k, c in enumerate(stack3_cells) if c.source.startswith("order = sorted(RESULTS"))
cells.append(nbf.v4.new_markdown_cell("## 2. Summary and the candidate submission files"))
summ = copy.deepcopy(stack3_cells[i_sum])
summ.source = summ.source.replace("q4_stack3_results.npz", "q4_stack6_results.npz")
assert "q4_stack6_results.npz" in summ.source
cells.append(summ)
notebook(cells, "q4_stack6.ipynb", gpu=False)
