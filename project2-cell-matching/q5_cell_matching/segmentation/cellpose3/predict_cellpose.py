"""Run a fine-tuned Cellpose model on regions and cache label maps.  Run with .venv3/bin/python.

python predict_cellpose.py --model models/models/iv_v1 --which invivo --split val|train|test [--diam 10.5] [--flow 0.4] [--cellprob 0]
"""
import argparse, glob, os, time, json
import numpy as np, tifffile, pandas as pd
from cellpose import models, core, io, dynamics
dynamics.masks_to_flows_gpu = dynamics.masks_to_flows_cpu   # MPS path of masks_to_flows is broken (IndexError)
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--which", required=True, choices=["invivo", "exvivo"])
ap.add_argument("--split", required=True, choices=["val", "train", "test", "all_train"])
ap.add_argument("--diam", type=float, default=None, help="cell diameter in px; default = model diam_labels")
ap.add_argument("--flow", type=float, default=0.4)
ap.add_argument("--cellprob", type=float, default=0.0)
ap.add_argument("--out", default=None)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--augment", action="store_true", help="Cellpose test-time augmentation (flips, tile averaging)")
ap.add_argument("--tile-norm", type=int, default=0, help="Cellpose tile_norm_blocksize (0 = off)")
ap.add_argument("--sharpen", type=float, default=0.0, help="Cellpose sharpen_radius (0 = off)")
ap.add_argument("--gamma", type=float, default=1.0, help="intensity gamma applied before Cellpose (img/65535)**gamma")
ap.add_argument("--save-prob", default=None, help="directory to save the cellprob map (float16 tif) per region")
ap.add_argument("--bgsub", type=float, default=0.0, help="subtract a Gaussian background of this sigma (px) before Cellpose (0 = off)")
ap.add_argument("--only-subject", default=None, help="restrict to regions of this subject")
args = ap.parse_args()
DATA = "data/Project_2_Dataset"
use_gpu = core.use_gpu()
model = models.CellposeModel(gpu=use_gpu, pretrained_model=args.model)
diam = args.diam or float(model.diam_labels)
print("diam_labels", model.diam_labels, "using", diam)
name = os.path.basename(args.model)
out = args.out or f"cache/{name}_{args.which}_f{args.flow}_c{args.cellprob}_d{diam:g}"
os.makedirs(out, exist_ok=True)
if args.split == "test":
    ids = list(pd.read_csv(f"{DATA}/sample_submission.csv").sample_id); root = f"{DATA}/hidden_test"
else:
    meta = json.load(open(args.model.replace("models/models/", "models/") + ".json")) if os.path.exists(args.model.replace("models/models/", "models/") + ".json") else None
    ids = list(pd.read_csv(f"{DATA}/training/train_ground_truth.csv", usecols=["sample_id"]).sample_id); root = f"{DATA}/training"
    if args.split in ("val", "train") and meta:
        key = "val_files" if args.split == "val" else "train_files"
        import re
        keep = {re.match(r"(.+?)(_t\d+)?(_a\d+)?_img\.tif$", os.path.basename(f)).group(1) for f in meta[key] if f"/{args.which}" in f}
        ids = [i for i in ids if i in keep]
if args.only_subject: ids = [i for i in ids if i.startswith(args.only_subject)]
if args.limit: ids = ids[: args.limit]
fn = "invivo.tif" if args.which == "invivo" else "exvivo.tif"
for sid in ids:
    dst = f"{out}/{sid}.tif"
    if os.path.exists(dst): continue
    subj, _, reg = sid.partition("__")
    img = tifffile.imread(f"{root}/{subj}/{reg}/{fn}").astype(np.float32)
    if args.gamma != 1.0: img = (np.clip(img, 0, None) / 65535.0) ** args.gamma
    if args.bgsub > 0:
        import cv2
        img = np.clip(img - cv2.GaussianBlur(img, (0, 0), args.bgsub), 0, None)
    norm = True if (args.tile_norm == 0 and args.sharpen == 0) else dict(tile_norm_blocksize=args.tile_norm, sharpen_radius=args.sharpen, normalize=True)
    t0 = time.time()
    masks, flows, styles = model.eval(img, diameter=diam, channels=[0, 0], flow_threshold=args.flow, cellprob_threshold=args.cellprob, resample=True, normalize=norm, augment=args.augment)
    tifffile.imwrite(dst, masks.astype(np.uint16))
    if args.save_prob:
        os.makedirs(args.save_prob, exist_ok=True); tifffile.imwrite(f"{args.save_prob}/{sid}.tif", np.asarray(flows[2], dtype=np.float16))
    print(f"{sid} {img.shape} n={masks.max()} {time.time()-t0:.1f}s", flush=True)
print("done ->", out)
