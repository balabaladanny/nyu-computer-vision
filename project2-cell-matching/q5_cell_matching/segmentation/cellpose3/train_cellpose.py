"""Fine-tune Cellpose 3 (cyto3) on one modality.  Run with .venv3/bin/python.

python train_cellpose.py --which invivo --name iv_v1 --epochs 300
"""
import argparse, glob, os, time, json
import numpy as np, tifffile
from cellpose import models, train, core, io, dynamics
dynamics.masks_to_flows_gpu = dynamics.masks_to_flows_cpu   # MPS path of masks_to_flows is broken (IndexError)
io.logger_setup()
ap = argparse.ArgumentParser()
ap.add_argument("--which", required=True, choices=["invivo", "exvivo", "both", "exvivo_tiles", "invivo_aug", "exvivo_tiles_aug"])
ap.add_argument("--name", required=True)
ap.add_argument("--epochs", type=int, default=300)
ap.add_argument("--lr", type=float, default=0.005)
ap.add_argument("--sgd", action="store_true")
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--nimg", type=int, default=None, help="images sampled per epoch")
ap.add_argument("--holdout", default="3", help="regions per subject held out for validation (int) or 'none'")
ap.add_argument("--pretrained", default="cyto3")
ap.add_argument("--holdout-subject", default=None, help="leave-one-subject-out: hold out every region of this subject")
ap.add_argument("--diam_mean", type=float, default=30.0)
ap.add_argument("--gamma", type=float, default=1.0, help="apply (img/65535)**gamma to training images")
args = ap.parse_args()

HOLDOUT_IDX = [0, 5, 10]   # deterministic: sorted regions of each subject at these indices


import re
def region_of(f):
    return re.match(r"(.+?)(_t\d+)?(_a\d+)?_img\.tif$", os.path.basename(f)).group(1)


def split(files):
    """Hold out whole regions (indices HOLDOUT_IDX of the sorted regions of each subject), also for tiles."""
    files = sorted(files)
    regions = sorted({region_of(f) for f in files})
    by_subj = {}
    for r in regions:
        by_subj.setdefault(r.split("__")[0], []).append(r)
    val_regions = set()
    if args.holdout_subject:
        val_regions = {r for r in regions if r.startswith(args.holdout_subject)}
        tr = [f for f in files if region_of(f) not in val_regions]; va = [f for f in files if region_of(f) in val_regions]
        return tr, va
    for s, rs in by_subj.items():
        for i, r in enumerate(rs):
            if args.holdout != "none" and i in HOLDOUT_IDX[: int(args.holdout)]:
                val_regions.add(r)
    tr = [f for f in files if region_of(f) not in val_regions]; va = [f for f in files if region_of(f) in val_regions]
    return tr, va


def load(files):
    imgs = [tifffile.imread(f).astype(np.float32) for f in files]
    if args.gamma != 1.0: imgs = [(np.clip(im, 0, None) / 65535.0) ** args.gamma for im in imgs]
    labs = [tifffile.imread(f.replace("_img.tif", "_masks.tif")).astype(np.int32) for f in files]
    return imgs, labs

whichs = ["invivo", "exvivo"] if args.which == "both" else [args.which]
tr_files, va_files = [], []
for w in whichs:
    a, b = split(glob.glob(f"data/cp/{w}/*_img.tif")); tr_files += a; va_files += b
print(f"train {len(tr_files)} images, val {len(va_files)} images")
tr_imgs, tr_labs = load(tr_files)
va_imgs, va_labs = load(va_files) if va_files else ([], [])
# flows on CPU (the MPS path of masks_to_flows has an indexing bug)
import torch
from cellpose import dynamics
t0 = time.time()
tr_labs = dynamics.labels_to_flows(tr_labs, device=torch.device("cpu"))
va_labs = dynamics.labels_to_flows(va_labs, device=torch.device("cpu")) if va_labs else []
print("flows computed in", round(time.time() - t0), "s")

use_gpu = core.use_gpu()
model = models.CellposeModel(gpu=use_gpu, pretrained_model=args.pretrained, diam_mean=args.diam_mean) if os.path.exists(args.pretrained) else models.CellposeModel(gpu=use_gpu, model_type=args.pretrained, diam_mean=args.diam_mean)
t0 = time.time()
model_path, train_losses, test_losses = train.train_seg(
    model.net, train_data=tr_imgs, train_labels=tr_labs, test_data=va_imgs or None, test_labels=va_labs or None,
    channels=[0, 0], normalize=True, batch_size=args.batch, learning_rate=args.lr, SGD=args.sgd,
    n_epochs=args.epochs, weight_decay=1e-5, nimg_per_epoch=args.nimg, nimg_test_per_epoch=len(va_imgs) or None,
    rescale=True, min_train_masks=1, save_path="models", model_name=args.name, save_every=50)
print("saved", model_path, "in", round((time.time() - t0) / 60, 1), "min")
json.dump(dict(train_files=tr_files, val_files=va_files, args=vars(args), model_path=str(model_path),
               train_losses=[float(x) for x in np.ravel(train_losses)], test_losses=[float(x) for x in np.ravel(test_losses)]),
          open(f"models/{args.name}.json", "w"), indent=1)
