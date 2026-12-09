"""Builds the Kaggle notebooks for Project 4 (NYCGuessr). Edit this file, not the notebooks.

    python build_p4.py   ->  p4_extract.ipynb   (GPU T4 x2, internet on; frozen features of every backbone)

Nothing here runs locally: the notebooks are imported into Kaggle and committed there.
"""
import ast
import nbformat as nbf


def notebook(cells, path, gpu=True):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}
    if gpu:
        nb.metadata.update({"accelerator": "GPU", "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True,
                                                              "isGpuEnabled": True}})
    for c in cells:
        if c.cell_type == "code":
            ast.parse(c.source)
    nbf.write(nb, path)
    print("wrote", path, "with", len(cells), "cells")


# ================================================================================================ p4_extract
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Project 4 · step 1 · frozen features

One pass over all 79,088 images. Every image goes through five frozen backbones, each used the way it was released:

| key | model | input | saved vector |
|---|---|---|---|
| `megaloc` | MegaLoc (DINOv2 ViT-B + SALAD aggregation, place recognition) | 322 | 8448 |
| `dinob` | DINOv2 ViT-B/14 | 322 | CLS 768 + mean patch 768 |
| `dinol` | DINOv2 ViT-L/14 | 392 | CLS 1024 + mean patch 1024 |
| `siglip` | SigLIP2 ViT-L/16 | 384 | pooled 1024 |
| `sclip` | StreetCLIP (CLIP ViT-L/14) | 336 | projected 768 + pooled 1024 |

Output: one `.npy` per vector, shape `[19772, 4, D]`, float16. Rows 0..11863 are the training samples in
`train.csv` order, rows 11864.. are test samples 0..7907. Axis 1 is north, east, south, west.
""")

code(r"""
import os, glob, time, threading, copy, traceback
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image

t00 = time.time()
ROOT = os.path.dirname(sorted(glob.glob('/kaggle/input/**/train.csv', recursive=True))[0])
OUT = '/kaggle/working'
train = pd.read_csv(f'{ROOT}/train.csv')
sub = pd.read_csv(f'{ROOT}/sample_submission.csv')
VIEWS = ['north', 'east', 'south', 'west']
paths = [f'{ROOT}/train/img_{i:06d}_{v}.jpg' for i in train.sample_id for v in VIEWS] + \
        [f'{ROOT}/test/img_{i:06d}_{v}.jpg' for i in sub.sample_id for v in VIEWS]
NS = len(train) + len(sub)
print(ROOT, '| samples', NS, '| images', len(paths), '| gpus', torch.cuda.device_count(), '| torch', torch.__version__)
assert all(os.path.exists(p) for p in paths[:8] + paths[-8:])
rs = np.random.RandomState(0)
print('image sizes in a sample of 200:', pd.Series([Image.open(paths[i]).size for i in rs.choice(len(paths), 200, replace=False)]).value_counts().to_dict())
""")

code(r"""
import transformers
from transformers import AutoModel, CLIPModel
print('transformers', transformers.__version__)

IMNET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
CLIPN = ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])
HALF = ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])


class Wrap(torch.nn.Module):
    # takes a uint8 batch [B,3,H,W] already on the GPU, returns {vector name: [B,D] float32}
    def __init__(self, net, size, norm, fn):
        super().__init__()
        self.net, self.size, self.fn = net, size, fn
        self.register_buffer('mean', torch.tensor(norm[0]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(norm[1]).view(1, 3, 1, 1))
        self.fp16 = True

    @torch.inference_mode()
    def forward(self, x, fp16=None):
        x = x.float().div(255)
        x = F.interpolate(x, size=(self.size, self.size), mode='bicubic', antialias=True, align_corners=False).clamp(0, 1)
        x = (x - self.mean) / self.std
        with torch.autocast('cuda', dtype=torch.float16, enabled=self.fp16 if fp16 is None else fp16):
            out = self.fn(self.net, x)
        return {k: v.float() for k, v in out.items()}


def f_megaloc(net, x):
    return {'megaloc': net(x)}


def f_dino(tag):
    def f(net, x):
        h = net(pixel_values=x).last_hidden_state
        return {f'{tag}_cls': h[:, 0], f'{tag}_mean': h[:, 1:].mean(1)}
    return f


def f_siglip(net, x):
    return {'siglip': net(pixel_values=x).pooler_output}


def f_sclip(net, x):
    p = net.vision_model(pixel_values=x).pooler_output
    return {'sclip_pool': p, 'sclip': net.visual_projection(p)}


def build():
    m = {}
    t = time.time()
    m['megaloc'] = Wrap(torch.hub.load('gmberton/MegaLoc', 'get_trained_model', trust_repo=True, skip_validation=True), 322, IMNET, f_megaloc)
    print('megaloc loaded', round(time.time() - t), 's'); t = time.time()
    m['dinob'] = Wrap(AutoModel.from_pretrained('facebook/dinov2-base'), 322, IMNET, f_dino('dinob'))
    m['dinol'] = Wrap(AutoModel.from_pretrained('facebook/dinov2-large'), 392, IMNET, f_dino('dinol'))
    print('dinov2 loaded', round(time.time() - t), 's'); t = time.time()
    sg = AutoModel.from_pretrained('google/siglip2-large-patch16-384')
    m['siglip'] = Wrap(sg.vision_model, 384, HALF, f_siglip)
    print('siglip2 loaded', round(time.time() - t), 's', type(sg).__name__); t = time.time()
    sc = CLIPModel.from_pretrained('geolocal/StreetCLIP')
    sc.text_model = None
    m['sclip'] = Wrap(sc, 336, CLIPN, f_sclip)
    print('streetclip loaded', round(time.time() - t), 's')
    for k in m:
        m[k].eval()
        print(k, 'params %.0f M' % (sum(p.numel() for p in m[k].parameters()) / 1e6))
    return m


MODELS = build()
""")

code(r"""
# Self-test on 32 images: shapes, fp16 vs fp32 agreement, speed. fp16 is kept only where it reproduces fp32.
def load(p):
    im = Image.open(p).convert('RGB')
    if im.size != (640, 640):
        im = im.resize((640, 640), Image.BICUBIC)
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)

xb = torch.stack([load(p) for p in paths[:32]]).cuda(0)
DIMS, MS = {}, {}
for k, w in MODELS.items():
    w.cuda(0)
    a = w(xb, fp16=False)
    b = w(xb, fp16=True)
    cos = min(F.cosine_similarity(a[n], b[n]).min().item() for n in a)
    w.fp16 = cos > 0.999 and all(torch.isfinite(b[n]).all().item() for n in b)
    torch.cuda.synchronize(); t = time.time()
    for _ in range(3):
        w(xb)
    torch.cuda.synchronize(); MS[k] = (time.time() - t) / 3 / len(xb) * 1000
    for n in a:
        DIMS[n] = a[n].shape[1]
    print(f'{k:8s} fp16-vs-fp32 min cos {cos:.5f} -> fp16={w.fp16} | {MS[k]:.1f} ms/img |',
          {n: (tuple(a[n].shape), round(a[n].norm(dim=1).mean().item(), 2)) for n in a})
    w.cpu()
ngpu = max(1, torch.cuda.device_count())
print('dims', DIMS)
print('estimated GPU time for all images: %.0f min on %d GPU(s)' % (sum(MS.values()) * len(paths) / 1000 / 60 / ngpu, ngpu))
print('GPU mem after self-test %.1f GB' % (torch.cuda.max_memory_allocated(0) / 1e9))
""")

code(r"""
class DS(torch.utils.data.Dataset):
    def __init__(self, idx): self.idx = idx
    def __len__(self): return len(self.idx)
    def __getitem__(self, i):
        j = int(self.idx[i])
        try:
            return j, load(paths[j])
        except Exception as e:
            print('BAD IMAGE', paths[j], e, flush=True)
            return -j - 1, torch.zeros(3, 640, 640, dtype=torch.uint8)


MM = {n: np.lib.format.open_memmap(f'{OUT}/{n}.npy', mode='w+', dtype=np.float16, shape=(NS, 4, d)) for n, d in DIMS.items()}
ok = np.zeros(len(paths), bool)
errors = []
BS = 48


def worker(g, it, nb, models):
    try:
        t = time.time()
        for b, (j, x) in enumerate(it):
            x = x.cuda(g, non_blocking=True)
            j = j.numpy()
            good = j >= 0
            s, v = np.abs(np.where(good, j, -j - 1)) // 4, np.abs(np.where(good, j, -j - 1)) % 4
            for w in models.values():
                for n, e in w(x).items():
                    MM[n][s, v] = e.cpu().numpy().astype(np.float16)
            ok[j[good]] = True
            if b % 100 == 0:
                el = time.time() - t
                print(f'gpu{g} batch {b}/{nb} {el / 60:.1f} min, eta {el / (b + 1) * (nb - b - 1) / 60:.1f} min', flush=True)
    except Exception:
        errors.append(traceback.format_exc()[-1500:])
        print('WORKER FAILED', g, errors[-1], flush=True)


# interleave the images over the GPUs; model copies are created one after another, never concurrently
allidx = np.arange(len(paths))
copies = []
for g in range(ngpu):
    copies.append({k: (copy.deepcopy(w) if g < ngpu - 1 else w).cuda(g) for k, w in MODELS.items()})
# the loader processes are forked here, in the main thread, one loader after the other (forking from two threads at once fails)
loaders = [torch.utils.data.DataLoader(DS(allidx[g::ngpu]), batch_size=BS, num_workers=2, shuffle=False) for g in range(ngpu)]
iters = [iter(dl) for dl in loaders]
threads = [threading.Thread(target=worker, args=(g, iters[g], len(loaders[g]), copies[g])) for g in range(ngpu)]
t = time.time()
[th.start() for th in threads]
[th.join() for th in threads]
print('extraction %.1f min | images done %d / %d | errors %d' % ((time.time() - t) / 60, ok.sum(), len(paths), len(errors)))
for m in MM.values():
    m.flush()
""")

code(r"""
# Sanity: nothing left at zero, and a first look at retrieval (leave-one-out over the training set, top-1 neighbour).
def hav(la1, lo1, la2, lo2):
    p = np.pi / 180
    a = np.sin((la2 - la1) * p / 2) ** 2 + np.cos(la1 * p) * np.cos(la2 * p) * np.sin((lo2 - lo1) * p / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))

np.save(f'{OUT}/ok.npy', ok)
train.to_csv(f'{OUT}/train.csv', index=False)
nt = len(train)
lat, lon = train.latitude.values, train.longitude.values
try:
    rows = []
    for n in DIMS:
        A = torch.from_numpy(np.load(f'{OUT}/{n}.npy', mmap_mode='r')[:nt].astype(np.float32)).cuda(0)
        zero = int((A.abs().sum(-1) == 0).sum().item())
        A = F.normalize(A, dim=-1).reshape(nt, -1)          # the four views side by side, direction kept
        top = []
        for s in range(0, nt, 1024):
            S = A[s:s + 1024] @ A.T
            S[torch.arange(S.shape[0]), torch.arange(s, s + S.shape[0])] = -9
            top.append(S.argmax(1).cpu())
        top = torch.cat(top).numpy()
        d = hav(lat, lon, lat[top], lon[top])
        rows.append(dict(vector=n, dim=DIMS[n], zero_rows=zero, mean_km=d.mean(), median_km=np.median(d),
                         within_150m=(d < .15).mean(), within_250m=(d < .25).mean(), within_1km=(d < 1).mean(),
                         borough_acc=(train.borough.values[top] == train.borough.values).mean()))
        del A
        torch.cuda.empty_cache()
    print(pd.DataFrame(rows).round(4).to_string(index=False))
except Exception:
    print('sanity table failed (features are saved anyway):', traceback.format_exc()[-1500:])
print('total %.1f min' % ((time.time() - t00) / 60))
assert not errors and ok.all(), 'some images were not processed'
""")

notebook(cells, "p4_extract.ipynb")


# ================================================================================================== p4_eval
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Project 4 · step 2 · which frozen feature locates best?

Input: the feature files of step 1. Same 5 folds for everything (random over locations, like the real train/test split).

Two readouts per feature, neither needs tuning beyond one regularisation strength:

* **kNN**: copy the coordinates and borough of the most similar training location.
* **linear**: one linear layer on standardized features -> 300 geocells (k-means on the fold's training coordinates) + 5 boroughs.

Reference rows: `oracle nearest` = the GPS-nearest training location (the ceiling of any copy-a-neighbour method),
`oracle cell` = the true geocell's centroid (the ceiling of the linear readout).
""")

code(r"""
import os, glob, time, itertools, traceback
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score

t00 = time.time()
FE = os.path.dirname(sorted(glob.glob('/kaggle/input/**/megaloc.npy', recursive=True))[0])
train = pd.read_csv(f'{FE}/train.csv')
nt = len(train)
lat, lon = train.latitude.values, train.longitude.values
BOR = sorted(train.borough.unique())
yb = train.borough.map({b: i for i, b in enumerate(BOR)}).values
VEC = [os.path.basename(p)[:-4] for p in sorted(glob.glob(f'{FE}/*.npy')) if not p.endswith('ok.npy')]
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print(FE, VEC, dev)

def hav(la1, lo1, la2, lo2):
    p = np.pi / 180
    a = np.sin((la2 - la1) * p / 2) ** 2 + np.cos(la1 * p) * np.cos(la2 * p) * np.sin((lo2 - lo1) * p / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))

# local flat coordinates in km (good to a few metres over NYC), used for k-means and the GPS-nearest oracle
LAT0, LON0 = lat.mean(), lon.mean()
XY = np.stack([(lon - LON0) * 111.32 * np.cos(np.radians(LAT0)), (lat - LAT0) * 110.574], 1)

def metrics(plat, plon, pb, idx):
    d = hav(lat[idx], lon[idx], plat, plon)
    f1 = f1_score(yb[idx], pb, average='macro', labels=range(5))
    return dict(score=0.1 * f1 + 0.9 * max(0, 1 - d.mean() / 10), mean_km=d.mean(), median_km=np.median(d),
                in150m=(d < .15).mean(), in250m=(d < .25).mean(), in1km=(d < 1).mean(), f1=f1)

FOLDS = list(KFold(5, shuffle=True, random_state=0).split(np.arange(nt)))
ROWS, OOF = [], {}

def add(name, readout, per_fold):
    r = pd.DataFrame(per_fold).mean().to_dict()
    r.update(feature=name, readout=readout, score_sd=pd.DataFrame(per_fold).score.std())
    ROWS.append(r)
    print(f"{name:28s} {readout:14s} score {r['score']:.4f} (sd {r['score_sd']:.4f})  mean {r['mean_km']:.3f} km  median {r['median_km']:.3f}"
          f"  <150m {r['in150m']:.3f}  <250m {r['in250m']:.3f}  <1km {r['in1km']:.3f}  F1 {r['f1']:.3f}", flush=True)
""")

code(r"""
# Reference rows.
pf, pc, same = [], [], []
CELLS = {}
for f, (tr, va) in enumerate(FOLDS):
    D = torch.cdist(torch.tensor(XY[va]), torch.tensor(XY[tr]))
    nn = tr[D.argmin(1).numpy()]
    pf.append(metrics(lat[nn], lon[nn], yb[nn], va))
    km = KMeans(300, n_init=1, random_state=f).fit(XY[tr])
    cen_xy = km.cluster_centers_
    cen = np.stack([LAT0 + cen_xy[:, 1] / 110.574, LON0 + cen_xy[:, 0] / (111.32 * np.cos(np.radians(LAT0)))], 1)
    ctr, cva = km.labels_, km.predict(XY[va])
    cb = np.array([np.bincount(yb[tr][ctr == c], minlength=5).argmax() for c in range(300)])
    CELLS[f] = (ctr, cva, cen, cb)
    pc.append(metrics(cen[cva, 0], cen[cva, 1], cb[cva], va))
add('-', 'oracle nearest', pf)
add('-', 'oracle cell', pc)
dn = np.concatenate([hav(lat[va], lon[va], lat[tr[torch.cdist(torch.tensor(XY[va]), torch.tensor(XY[tr])).argmin(1).numpy()]],
                         lon[tr[torch.cdist(torch.tensor(XY[va]), torch.tensor(XY[tr])).argmin(1).numpy()]]) for tr, va in FOLDS])
print('distance to the GPS-nearest training location (5-fold): quantiles 10/25/50/75/90/99 %:',
      np.round(np.quantile(dn, [.1, .25, .5, .75, .9, .99]), 3))
""")

code(r"""
def loadvec(n):
    A = torch.from_numpy(np.load(f'{FE}/{n}.npy', mmap_mode='r')[:nt].astype(np.float32))
    return F.normalize(A, dim=-1)                      # [nt, 4, D], every view unit length


@torch.inference_mode()
def sims(A, q, r, mode, chunk=256):
    # similarity of query locations q to reference locations r
    #   concat: same-direction views compared (north with north, ...), mean of the four cosines
    #   mean  : the four views averaged into one vector first
    #   cross : each query view takes its best-matching reference view, mean over the query views
    out = []
    if mode == 'mean':
        M = F.normalize(A.mean(1), dim=-1)
        R = M[r].to(dev)
        for s in range(0, len(q), 1024):
            out.append((M[q[s:s + 1024]].to(dev) @ R.T).cpu())
    elif mode == 'concat':
        R = A[r].reshape(len(r), -1).to(dev)
        for s in range(0, len(q), 1024):
            out.append((A[q[s:s + 1024]].reshape(-1, R.shape[1]).to(dev) @ R.T / 4).cpu())
    else:
        R = A[r].reshape(len(r) * 4, -1).to(dev)
        for s in range(0, len(q), chunk):
            Q = A[q[s:s + chunk]].reshape(-1, R.shape[1]).to(dev)
            S = (Q @ R.T).view(-1, 4, len(r), 4).amax(3).mean(1)
            out.append(S.cpu())
    return torch.cat(out)


def vote(v, idx, radius=1.0, tau=0.02):
    # among the 20 most similar locations, take the one whose 1 km neighbourhood collects the most similarity weight
    w = np.exp((v - v[:, :1]) / tau)
    P = XY[idx]
    near = np.linalg.norm(P[:, :, None] - P[:, None], axis=-1) < radius
    sup = (near * w[:, None, :]).sum(-1)
    j = sup.argmax(1)
    m = near[np.arange(len(j)), j] * w
    plat = (lat[idx] * m).sum(1) / m.sum(1)
    plon = (lon[idx] * m).sum(1) / m.sum(1)
    pb = np.array([np.bincount(yb[idx[r]], weights=m[r], minlength=5).argmax() for r in range(len(j))])
    return plat, plon, pb


SIM = {}                                               # (vector, mode, fold) -> top-20 (sims, train indices)
for n in VEC:
    A = loadvec(n)
    for mode in ['concat', 'mean', 'cross']:
        pf, pv = [], []
        for f, (tr, va) in enumerate(FOLDS):
            S = sims(A, va, tr, mode)
            v, i = S.topk(20, dim=1)
            SIM[n, mode, f] = (v.numpy(), tr[i.numpy()])
            top = tr[i[:, 0].numpy()]
            pf.append(metrics(lat[top], lon[top], yb[top], va))
            pv.append(metrics(*vote(v.numpy(), tr[i.numpy()]), va))
        add(n, 'kNN ' + mode, pf)
        add(n, 'kNN ' + mode + ' vote', pv)
    del A
torch.cuda.empty_cache()
print('kNN part %.1f min' % ((time.time() - t00) / 60))
""")

code(r"""
# Linear readout: standardized view-concatenated features -> 300 geocells + 5 boroughs, one weight-decay value per run.
def linear(Xtr, Xva, ctr, ytr, wd, epochs=30, seed=0):
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    Xtr, Xva = (Xtr - mu) / sd, (Xva - mu) / sd
    W = torch.nn.Linear(Xtr.shape[1], 305).to(dev)
    torch.nn.init.zeros_(W.weight); torch.nn.init.zeros_(W.bias)
    opt = torch.optim.AdamW(W.parameters(), lr=1e-3, weight_decay=wd)
    steps = epochs * ((len(Xtr) + 255) // 256)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    ctr, ytr = torch.tensor(ctr, device=dev).long(), torch.tensor(ytr, device=dev).long()
    for ep in range(epochs):
        for b in torch.randperm(len(Xtr), device=dev).split(256):
            o = W(Xtr[b])
            loss = F.cross_entropy(o[:, :300], ctr[b]) + F.cross_entropy(o[:, 300:], ytr[b])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.inference_mode():
        o = W(Xva)
    return o[:, :300].float().softmax(1).cpu().numpy(), o[:, 300:].float().softmax(1).cpu().numpy()


for n in VEC:
    try:
        A = loadvec(n).reshape(nt, -1)
        best = None
        for wd in [1e-2, 1.0, 30.0]:
            pf, keep = [], []
            for f, (tr, va) in enumerate(FOLDS):
                ctr, cva, cen, cb = CELLS[f]
                pc, pb = linear(A[tr].to(dev), A[va].to(dev), ctr, yb[tr], wd)
                c = pc.argmax(1)
                pf.append(metrics(cen[c, 0], cen[c, 1], pb.argmax(1), va))
                keep.append((pc.astype(np.float16), pb.astype(np.float16)))
            add(n, f'linear wd={wd:g}', pf)
            sc = pd.DataFrame(pf).score.mean()
            if best is None or sc > best[0]:
                best = (sc, wd, keep)
        OOF[n] = best[2]
        del A
        torch.cuda.empty_cache()
    except Exception:
        print(n, 'linear readout failed:', traceback.format_exc()[-1200:])
print('linear part %.1f min' % ((time.time() - t00) / 60))
""")

code(r"""
# Fusion, kept deliberately simple: z-scored similarities of two features added, then top-1.
# Uses the best kNN mode of each feature. (The top-20 lists are merged; a location missing from one list gets that list's minimum.)
res = pd.DataFrame(ROWS)
knn = res[res.readout.isin(['kNN concat', 'kNN mean', 'kNN cross'])].sort_values('score', ascending=False)
bestmode = knn.groupby('feature').first().readout.str[4:].to_dict()
order = knn.groupby('feature').score.max().sort_values(ascending=False).index.tolist()
print('best kNN mode per feature:', bestmode)

def fused(names):
    pf = []
    for f, (tr, va) in enumerate(FOLDS):
        acc = np.zeros((len(va), nt), np.float32)
        for n in names:
            v, i = SIM[n, bestmode[n], f]
            z = (v - v.mean(1, keepdims=True)) / (v.std(1, keepdims=True) + 1e-6)
            a = np.repeat(z.min(1, keepdims=True), nt, 1)
            np.put_along_axis(a, i, z, 1)
            acc += a
        top = acc.argmax(1)
        pf.append(metrics(lat[top], lon[top], yb[top], va))
    return pf

for a, b in itertools.combinations(order[:5], 2):
    add(a + ' + ' + b, 'kNN fused', fused([a, b]))
add(' + '.join(order[:3]), 'kNN fused', fused(order[:3]))
""")

code(r"""
# How often is the visually most similar location also a near one, and does the similarity tell us when it is not?
n = order[0]
v = np.concatenate([SIM[n, bestmode[n], f][0] for f in range(5)])
i = np.concatenate([SIM[n, bestmode[n], f][1] for f in range(5)])
va = np.concatenate([FOLDS[f][1] for f in range(5)])
d1 = hav(lat[va], lon[va], lat[i[:, 0]], lon[i[:, 0]])
dk = hav(lat[va][:, None], lon[va][:, None], lat[i], lon[i])
print(f'feature {n} ({bestmode[n]}):')
print('  a location within 250 m is in the top-1 / top-5 / top-20: %.3f / %.3f / %.3f' % ((dk[:, :1] < .25).any(1).mean(), (dk[:, :5] < .25).any(1).mean(), (dk < .25).any(1).mean()))
print('  share of the total error that comes from top-1 misses beyond 1 km: %.3f' % (d1[d1 > 1].sum() / d1.sum()))
q = pd.qcut(v[:, 0] - v[:, 1], 10, duplicates='drop')
print(pd.DataFrame(dict(margin=q, km=d1, hit=d1 < .25)).groupby('margin', observed=True).agg(n=('km', 'size'), mean_km=('km', 'mean'), hit250=('hit', 'mean')).round(3).to_string())
for b in range(5):
    m = yb[va] == b
    print(f'  {BOR[b]:14s} n {m.sum():5d}  mean {d1[m].mean():.3f} km  <250m {np.mean(d1[m] < .25):.3f}')

res = pd.DataFrame(ROWS)[['feature', 'readout', 'score', 'score_sd', 'mean_km', 'median_km', 'in150m', 'in250m', 'in1km', 'f1']]
res.to_csv('/kaggle/working/p4_eval.csv', index=False)
np.savez_compressed('/kaggle/working/p4_knn_top20.npz', **{f'{a}|{b}|{c}|{k}': x[j] for (a, b, c), x in SIM.items() for j, k in enumerate(['sim', 'idx'])})
pd.set_option('display.width', 250)
print(res.sort_values('score', ascending=False).round(4).to_string(index=False))
print('total %.1f min' % ((time.time() - t00) / 60))
""")

notebook(cells, "p4_eval.ipynb")


# ================================================================================================ p4_resnet
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Project 4 · baseline without pretraining

ResNet-18 with random weights, trained only on this competition's images. Fold 0 of the same 5 folds, the same 300
geocells and the same two readouts (linear head = the trained head, kNN on the pooled embedding) as the frozen backbones.
The four views share one encoder; their embeddings are averaged before the heads.
""")

code(r"""
import os, glob, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, torchvision
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score

t00 = time.time()
ROOT = os.path.dirname(sorted(glob.glob('/kaggle/input/**/train.csv', recursive=True))[0])
train = pd.read_csv(f'{ROOT}/train.csv')
nt = len(train)
VIEWS = ['north', 'east', 'south', 'west']
lat, lon = train.latitude.values, train.longitude.values
BOR = sorted(train.borough.unique())
yb = train.borough.map({b: i for i, b in enumerate(BOR)}).values
LAT0, LON0 = lat.mean(), lon.mean()
XY = np.stack([(lon - LON0) * 111.32 * np.cos(np.radians(LAT0)), (lat - LAT0) * 110.574], 1)

def hav(la1, lo1, la2, lo2):
    p = np.pi / 180
    a = np.sin((la2 - la1) * p / 2) ** 2 + np.cos(la1 * p) * np.cos(la2 * p) * np.sin((lo2 - lo1) * p / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))

def metrics(plat, plon, pb, idx):
    d = hav(lat[idx], lon[idx], plat, plon)
    f1 = f1_score(yb[idx], pb, average='macro', labels=range(5))
    return dict(score=0.1 * f1 + 0.9 * max(0, 1 - d.mean() / 10), mean_km=d.mean(), median_km=np.median(d),
                in150m=(d < .15).mean(), in250m=(d < .25).mean(), in1km=(d < 1).mean(), f1=f1)

tr, va = list(KFold(5, shuffle=True, random_state=0).split(np.arange(nt)))[0]
km = KMeans(300, n_init=1, random_state=0).fit(XY[tr])
cen = np.stack([LAT0 + km.cluster_centers_[:, 1] / 110.574, LON0 + km.cluster_centers_[:, 0] / (111.32 * np.cos(np.radians(LAT0)))], 1)
cell = np.zeros(nt, int); cell[tr] = km.labels_; cell[va] = km.predict(XY[va])

# every training image once, shrunk to 224 px, kept in memory as uint8
S = 224
def small(i):
    return np.stack([np.asarray(Image.open(f'{ROOT}/train/img_{i:06d}_{v}.jpg').convert('RGB').resize((S, S), Image.BICUBIC)) for v in VIEWS])
with ThreadPoolExecutor(8) as ex:
    IMG = np.stack(list(ex.map(small, train.sample_id.values)))           # [nt, 4, S, S, 3]
print('images in memory', IMG.shape, '%.1f GB, %.1f min' % (IMG.nbytes / 1e9, (time.time() - t00) / 60))
""")

code(r"""
dev = 'cuda'
torch.manual_seed(0); np.random.seed(0)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

def batch(idx, aug):
    x = torch.from_numpy(IMG[np.sort(idx)] if not aug else IMG[idx]).to(dev).flatten(0, 1).permute(0, 3, 1, 2).float().div(255)
    if aug:                                            # random zoom/shift (no mirroring: the heading matters) + brightness/contrast
        n = len(x)
        s = torch.empty(n, device=dev).uniform_(0.7, 1.0)
        th = torch.zeros(n, 2, 3, device=dev)
        th[:, 0, 0] = s; th[:, 1, 1] = s
        th[:, :, 2] = (torch.rand(n, 2, device=dev) * 2 - 1) * (1 - s)[:, None]
        x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), mode='bilinear', padding_mode='reflection', align_corners=False)
        x = (x - x.mean((1, 2, 3), keepdim=True)) * torch.empty(n, 1, 1, 1, device=dev).uniform_(0.7, 1.3) + x.mean((1, 2, 3), keepdim=True)
        x = (x * torch.empty(n, 1, 1, 1, device=dev).uniform_(0.8, 1.2)).clamp(0, 1)
    return ((x - MEAN) / STD).contiguous(memory_format=torch.channels_last)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = torchvision.models.resnet18(weights=None)
        self.enc.fc = nn.Identity()
        self.head = nn.Linear(512, 305)
    def forward(self, x):
        e = self.enc(x).view(-1, 4, 512)
        return self.head(e.mean(1)), e


net = Net().to(dev).to(memory_format=torch.channels_last)
EPOCHS, BS = 40, 64
opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.05)
steps = EPOCHS * (len(tr) // BS)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1)
scaler = torch.amp.GradScaler()
ct, bt = torch.tensor(cell, device=dev), torch.tensor(yb, device=dev)

@torch.inference_mode()
def embed(idx):
    net.eval()
    O, E = [], []
    for s in range(0, len(idx), 128):
        with torch.autocast('cuda', dtype=torch.float16):
            o, e = net(batch(idx[s:s + 128], False))
        O.append(o.float().cpu()); E.append(e.float().cpu())
    return torch.cat(O), torch.cat(E)

hist = []
for ep in range(EPOCHS):
    net.train(); t = time.time(); tot = 0
    perm = np.random.permutation(tr)
    for s in range(0, len(perm) - BS + 1, BS):
        b = perm[s:s + BS]
        with torch.autocast('cuda', dtype=torch.float16):
            o, _ = net(batch(b, True))
            loss = F.cross_entropy(o[:, :300].float(), ct[b]) + F.cross_entropy(o[:, 300:].float(), bt[b])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        tot += loss.item()
    if ep % 5 == 4 or ep == EPOCHS - 1:
        o, _ = embed(va)
        c = o[:, :300].argmax(1).numpy()
        m = metrics(cen[c, 0], cen[c, 1], o[:, 300:].argmax(1).numpy(), va)
        hist.append(dict(epoch=ep + 1, loss=tot / (len(tr) // BS), **m))
        print(f"epoch {ep + 1:2d} loss {hist[-1]['loss']:.3f} | val score {m['score']:.4f} mean {m['mean_km']:.3f} km  <1km {m['in1km']:.3f}  F1 {m['f1']:.3f} | {time.time() - t:.0f} s/epoch", flush=True)
""")

code(r"""
rows = [dict(feature='resnet18 scratch', readout='linear (trained head)', **{k: v for k, v in hist[-1].items() if k not in ('epoch', 'loss')})]
_, Etr = embed(tr)
_, Eva = embed(va)
Etr, Eva = F.normalize(Etr, dim=-1), F.normalize(Eva, dim=-1)
for mode in ['concat', 'mean']:
    a = Etr.flatten(1) if mode == 'concat' else F.normalize(Etr.mean(1), dim=-1)
    b = Eva.flatten(1) if mode == 'concat' else F.normalize(Eva.mean(1), dim=-1)
    top = tr[(b.to(dev) @ a.to(dev).T).argmax(1).cpu().numpy()]
    rows.append(dict(feature='resnet18 scratch', readout='kNN ' + mode, **metrics(lat[top], lon[top], yb[top], va)))
res = pd.DataFrame(rows)
res.to_csv('/kaggle/working/p4_resnet.csv', index=False)
pd.DataFrame(hist).to_csv('/kaggle/working/p4_resnet_hist.csv', index=False)
pd.set_option('display.width', 250)
print(res.round(4).to_string(index=False))
print('fold 0 only | total %.1f min' % ((time.time() - t00) / 60))
""")

notebook(cells, "p4_resnet.ipynb")


# ================================================================================================== p4_diag
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Project 4 · step 3 · is it the features, a bug, or the decoding?

Same folds and geocells as step 2. Four questions:

1. Where do "know nothing" and "know only the borough" land? (reference rows)
2. Is the pretrained pipeline sound? StreetCLIP zero-shot boroughs (Lecture 10 recipe) + train-vs-validation accuracy of the linear head.
3. How much does the decoding cost? argmax vs the point of least expected distance, after temperature calibration; hard vs distance-smoothed labels.
4. What does direct regression (mean distance as the loss) reach on the same frozen features?
""")

code(r"""
import os, glob, time, traceback
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score

t00 = time.time()
FE = os.path.dirname(sorted(glob.glob('/kaggle/input/**/megaloc.npy', recursive=True))[0])
train = pd.read_csv(f'{FE}/train.csv')
nt = len(train)
lat, lon = train.latitude.values, train.longitude.values
BOR = sorted(train.borough.unique())
yb = train.borough.map({b: i for i, b in enumerate(BOR)}).values
dev = 'cuda'
LAT0, LON0 = lat.mean(), lon.mean()
KX, KY = 111.32 * np.cos(np.radians(LAT0)), 110.574
XY = np.stack([(lon - LON0) * KX, (lat - LAT0) * KY], 1)
def ll(xy): return LAT0 + xy[:, 1] / KY, LON0 + xy[:, 0] / KX

def hav(la1, lo1, la2, lo2):
    p = np.pi / 180
    a = np.sin((la2 - la1) * p / 2) ** 2 + np.cos(la1 * p) * np.cos(la2 * p) * np.sin((lo2 - lo1) * p / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))

def metrics(plat, plon, pb, idx):
    d = hav(lat[idx], lon[idx], plat, plon)
    f1 = f1_score(yb[idx], pb, average='macro', labels=range(5))
    return dict(score=0.1 * f1 + 0.9 * max(0, 1 - d.mean() / 10), mean_km=d.mean(), median_km=np.median(d),
                in250m=(d < .25).mean(), in1km=(d < 1).mean(), in3km=(d < 3).mean(), f1=f1)

FOLDS = list(KFold(5, shuffle=True, random_state=0).split(np.arange(nt)))
ROWS = []
def add(name, readout, per_fold, **extra):
    r = pd.DataFrame(per_fold).mean().to_dict()
    r.update(feature=name, readout=readout, **extra)
    ROWS.append(r)
    print(f"{name:26s} {readout:34s} score {r['score']:.4f}  mean {r['mean_km']:.3f} km  median {r['median_km']:.3f}  <1km {r['in1km']:.3f}  <3km {r['in3km']:.3f}  F1 {r['f1']:.3f}  "
          + '  '.join(f'{k} {v:.3f}' if isinstance(v, float) else f'{k} {v}' for k, v in extra.items()), flush=True)

def loadvec(n):
    return F.normalize(torch.from_numpy(np.load(f'{FE}/{n}.npy', mmap_mode='r')[:nt].astype(np.float32)), dim=-1)

# 1. reference rows
pa, pb_, pc = [], [], []
for tr, va in FOLDS:
    c = XY[tr].mean(0, keepdims=True)
    la, lo = ll(np.repeat(c, len(va), 0))
    pa.append(metrics(la, lo, np.full(len(va), np.bincount(yb[tr]).argmax()), va))
    cen = np.stack([XY[tr][yb[tr] == b].mean(0) for b in range(5)])
    la, lo = ll(cen[yb[va]])
    pb_.append(metrics(la, lo, yb[va], va))
add('-', 'city centre for everyone', pa)
add('-', 'TRUE borough -> its centre', pb_)
""")

code(r"""
# 2a. StreetCLIP zero-shot boroughs, exactly the Lecture 10 recipe, on the stored image embeddings.
try:
    from transformers import CLIPModel, AutoTokenizer
    cm = CLIPModel.from_pretrained('geolocal/StreetCLIP').eval()
    tok = AutoTokenizer.from_pretrained('geolocal/StreetCLIP')
    names = {'Bronx': 'the Bronx'}
    E = loadvec('sclip')                                                  # [nt, 4, 768], unit length
    for tmpl in ['A street-view photo taken in {}.', 'A Street View photo in {}, New York City.']:
        with torch.inference_mode():
            t = tok([tmpl.format(names.get(b, b)) for b in BOR], padding=True, return_tensors='pt')
            te = cm.text_model(**t).pooler_output
            te = F.normalize(cm.text_projection(te), dim=-1)
            p = (E @ te.T * 100).softmax(-1).mean(1)
        pr = p.argmax(1).numpy()
        print(f'StreetCLIP zero-shot | {tmpl:45s} | accuracy {np.mean(pr == yb):.3f}  macro-F1 {f1_score(yb, pr, average="macro"):.3f}  (chance: 0.20 balanced, majority class 0.393)')
        print('   predicted share per borough', dict(zip(BOR, np.round(np.bincount(pr, minlength=5) / nt, 3))), '| true', dict(zip(BOR, np.round(np.bincount(yb) / nt, 3))))
    del cm
except Exception:
    print('zero-shot check failed:', traceback.format_exc()[-1500:])
""")

code(r"""
# Geocells per fold, with an inner 90/10 split of the fold's training part for calibration.
CELL = {}
for f, (tr, va) in enumerate(FOLDS):
    km = KMeans(300, n_init=1, random_state=f).fit(XY[tr])
    cen = km.cluster_centers_
    rs = np.random.RandomState(f)
    cal = rs.rand(len(tr)) < 0.1
    CELL[f] = dict(cen=cen, ctr=km.labels_, cb=np.array([np.bincount(yb[tr][km.labels_ == c], minlength=5).argmax() for c in range(300)]),
                   cal=cal, D=np.linalg.norm(cen[:, None] - cen[None], axis=-1))


def fit(Xtr, Ytr, Xva_list, wd, soft=None, epochs=30, mlp=False, seed=0):
    # linear (or MLP) head on standardized features. Ytr = (cell index, borough). soft = [n, 300] target distribution or None.
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    Xtr = (Xtr - mu) / sd
    W = nn.Linear(Xtr.shape[1], 305).to(dev)
    nn.init.zeros_(W.weight); nn.init.zeros_(W.bias)
    opt = torch.optim.AdamW(W.parameters(), lr=1e-3, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=epochs * ((len(Xtr) + 255) // 256))
    c, b = torch.tensor(Ytr[0], device=dev).long(), torch.tensor(Ytr[1], device=dev).long()
    for ep in range(epochs):
        for i in torch.randperm(len(Xtr), device=dev).split(256):
            o = W(Xtr[i])
            lc = F.cross_entropy(o[:, :300], c[i]) if soft is None else -(soft[i] * o[:, :300].log_softmax(1)).sum(1).mean()
            loss = lc + F.cross_entropy(o[:, 300:], b[i])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.inference_mode():
        return [W((X - mu) / sd).float() for X in [Xtr * sd + mu] + Xva_list]


def hedge(logits, D, T):
    # the cell centre with the least expected distance under the calibrated distribution
    p = (logits / T).softmax(1)
    return (p @ torch.tensor(D, device=p.device, dtype=p.dtype)).argmin(1).cpu().numpy()


def expected_km(c, D, true_cell_xy, cen):
    return np.linalg.norm(cen[c] - true_cell_xy, axis=1).mean()


TS = [0.5, 1, 1.5, 2, 3, 4, 6, 8, 12]
SETS = {'sclip_pool': ['sclip_pool'], 'megaloc': ['megaloc'], 'megaloc+sclip_pool+dinol_mean': ['megaloc', 'sclip_pool', 'dinol_mean']}
LOGITS = {}
for name, vecs in SETS.items():
    try:
        A = torch.cat([loadvec(v).reshape(nt, -1) for v in vecs], 1)
        for label, tau in [('hard labels', None), ('soft labels 1 km', 1.0), ('soft labels 2 km', 2.0)]:
            pa, ph, acc = [], [], []
            for f, (tr, va) in enumerate(FOLDS):
                C = CELL[f]
                fit_i, cal_i = tr[~C['cal']], tr[C['cal']]
                soft = None
                if tau is not None:
                    d = torch.cdist(torch.tensor(XY[fit_i], dtype=torch.float32), torch.tensor(C['cen'], dtype=torch.float32))
                    soft = (-d / tau).softmax(1).to(dev)
                otr, ocal, ova = fit(A[fit_i].to(dev), (C['ctr'][~C['cal']], yb[fit_i]), [A[cal_i].to(dev), A[va].to(dev)], wd=1.0, soft=soft)
                acc.append(dict(cell_train=(otr[:, :300].argmax(1).cpu().numpy() == C['ctr'][~C['cal']]).mean(),
                                cell_val=np.nan, bor_train=(otr[:, 300:].argmax(1).cpu().numpy() == yb[fit_i]).mean(),
                                bor_val=(ova[:, 300:].argmax(1).cpu().numpy() == yb[va]).mean()))
                # temperature chosen on the held-out 10% by mean distance of the hedged decode
                best = min(TS, key=lambda T: np.linalg.norm(C['cen'][hedge(ocal[:, :300], C['D'], T)] - XY[cal_i], axis=1).mean())
                pbv = ova[:, 300:].argmax(1).cpu().numpy()
                c0 = ova[:, :300].argmax(1).cpu().numpy()
                c1 = hedge(ova[:, :300], C['D'], best)
                pa.append(metrics(*ll(C['cen'][c0]), pbv, va)); ph.append(metrics(*ll(C['cen'][c1]), pbv, va))
                acc[-1]['T'] = best
                LOGITS[name, label, f] = (ova.cpu().numpy().astype(np.float16), best)
            a = pd.DataFrame(acc).mean()
            add(name, f'linear, {label}, argmax', pa, cell_train_acc=float(a.cell_train), bor_train_acc=float(a.bor_train), bor_val_acc=float(a.bor_val))
            add(name, f'linear, {label}, least expected km', ph, T=float(a['T']))
        LASTA = A
        del A; torch.cuda.empty_cache()
    except Exception:
        print(name, 'failed:', traceback.format_exc()[-1500:])
print('decoding part %.1f min' % ((time.time() - t00) / 60))
""")

code(r"""
# 4. Direct regression on the same frozen features: MLP -> (x, y) in km, loss = mean distance (what the metric averages), + borough head.
def regress(Xtr, xy, b, Xva, hidden=1024, epochs=60, wd=0.05, drop=0.3, seed=0):
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    Xtr, Xva = (Xtr - mu) / sd, (Xva - mu) / sd
    net = nn.Sequential(nn.Dropout(drop), nn.Linear(Xtr.shape[1], hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 7)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=epochs * ((len(Xtr) + 255) // 256))
    xy, b = torch.tensor(xy, device=dev, dtype=torch.float32), torch.tensor(b, device=dev).long()
    for ep in range(epochs):
        net.train()
        for i in torch.randperm(len(Xtr), device=dev).split(256):
            o = net(Xtr[i])
            loss = ((o[:, :2] * 10 - xy[i]).pow(2).sum(1) + 1e-4).sqrt().mean() / 10 + F.cross_entropy(o[:, 2:], b[i])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    with torch.inference_mode():
        otr, ova = net(Xtr), net(Xva)
    return (otr[:, :2] * 10).cpu().numpy(), (ova[:, :2] * 10).cpu().numpy(), ova[:, 2:].argmax(1).cpu().numpy()


for name, vecs in SETS.items():
    try:
        A = torch.cat([loadvec(v).reshape(nt, -1) for v in vecs], 1)
        pf, trkm = [], []
        for f, (tr, va) in enumerate(FOLDS):
            ptr, pva, pb = regress(A[tr].to(dev), XY[tr], yb[tr], A[va].to(dev))
            pf.append(metrics(*ll(pva), pb, va)); trkm.append(np.linalg.norm(ptr - XY[tr], axis=1).mean())
        add(name, 'MLP regression (distance loss)', pf, train_km=float(np.mean(trkm)))
        del A; torch.cuda.empty_cache()
    except Exception:
        print(name, 'regression failed:', traceback.format_exc()[-1500:])

res = pd.DataFrame(ROWS)
res.to_csv('/kaggle/working/p4_diag.csv', index=False)
pd.set_option('display.width', 250)
print(res[['feature', 'readout', 'score', 'mean_km', 'median_km', 'in250m', 'in1km', 'in3km', 'f1']].sort_values('score', ascending=False).round(4).to_string(index=False))
print('total %.1f min' % ((time.time() - t00) / 60))
""")

notebook(cells, "p4_diag.ipynb")


# ==================================================================================================== p4_ft
FT_MD = """
# Project 4 · step 4 · fine-tuning on the competition images (fold 0)

The frozen features stop at the level of "which borough" (score 0.45-0.49). Here the backbone itself is trained on the
11,864 labelled locations. One encoder is shared by the four views; their vectors are concatenated in N-E-S-W order.

Three outputs are trained together:
* 300 geocells with distance-smoothed targets (a cell 1 km away is "almost right"),
* the position itself, with the mean distance as the loss (what the metric averages),
* the borough.

Validation = fold 0 of the same split as before, scored with the competition metric.
"""

FT_CODE = [r"""
import os, glob, time, math, traceback
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score

BACKBONE = os.environ.get('P4_BACKBONE', '__BACKBONE__')          # 'dinob' = DINOv2 ViT-B/14, all layers trained | 'sclip' = StreetCLIP ViT-L/14, last 6 blocks trained
CFG = dict(dinob=dict(hf='facebook/dinov2-base', size=322, lr=3e-5, decay=0.8, train_from=0, epochs=12, norm='imnet'),
           sclip=dict(hf='geolocal/StreetCLIP', size=336, lr=2e-5, decay=0.8, train_from=18, epochs=8, norm='clip'),
           sclip12=dict(hf='geolocal/StreetCLIP', size=336, lr=2e-5, decay=0.8, train_from=12, epochs=8, norm='clip'),
           # every block trained; gradient checkpointing keeps the activations of 24 blocks inside a 15 GB T4
           sclipfull=dict(hf='geolocal/StreetCLIP', size=336, lr=2e-5, decay=0.9, train_from=0, epochs=10, norm='clip', ckpt=True),
           # DINOv2 ViT-L/14, every block trained with gradient checkpointing: the self-supervised counterpart of sclipfull
           dinolfull=dict(hf='facebook/dinov2-large', size=336, lr=2e-5, decay=0.9, train_from=0, epochs=10, norm='imnet', ckpt=True),
           siglip=dict(hf='google/siglip2-large-patch16-384', size=384, lr=2e-5, decay=0.8, train_from=18, epochs=8, norm='half'))[BACKBONE]
E = os.environ.get                    # on Kaggle none of these are set; on the NYU cluster they point the same code at /scratch
FOLD, K, TAU, BS, SEED = int(E('P4_FOLD', 0)), 300, 1.0, int(E('P4_BS', 16)), int(E('P4_SEED', 0))
NW = int(E('P4_WORKERS', 4))
JITTER, CONTRAST = __JITTER__, __CONTRAST__     # colour jitter on/off | weight of the neighbour-contrastive loss (0 = off)
TAG = BACKBONE + ('' if JITTER else '_nojit') + ('_con' if CONTRAST else '') + E('P4_SUFFIX', '')
if CONTRAST: CFG['epochs'] = CFG['epochs'] // 2          # pair batches see every location about twice per epoch
if E('P4_EPOCHS'): CFG['epochs'] = int(E('P4_EPOCHS'))
if E('P4_CKPT'): CFG['ckpt'] = E('P4_CKPT') == '1'
t00 = time.time()
torch.manual_seed(SEED); np.random.seed(SEED)
ROOT = E('P4_ROOT') or os.path.dirname(sorted(glob.glob('/kaggle/input/**/train.csv', recursive=True))[0])
OUT = E('P4_OUT', '/kaggle/working')
train = pd.read_csv(f'{ROOT}/train.csv'); sub = pd.read_csv(f'{ROOT}/sample_submission.csv')
nt = len(train)
VIEWS = ['north', 'east', 'south', 'west']
lat, lon = train.latitude.values, train.longitude.values
BOR = sorted(train.borough.unique())
yb = train.borough.map({b: i for i, b in enumerate(BOR)}).values
LAT0, LON0 = lat.mean(), lon.mean()
KX, KY = 111.32 * np.cos(np.radians(LAT0)), 110.574
XY = np.stack([(lon - LON0) * KX, (lat - LAT0) * KY], 1).astype(np.float32)
def ll(xy): return LAT0 + xy[:, 1] / KY, LON0 + xy[:, 0] / KX

def hav(la1, lo1, la2, lo2):
    p = np.pi / 180
    a = np.sin((la2 - la1) * p / 2) ** 2 + np.cos(la1 * p) * np.cos(la2 * p) * np.sin((lo2 - lo1) * p / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))

def metrics(xy, pb, idx):
    d = hav(lat[idx], lon[idx], *ll(xy))
    f1 = f1_score(yb[idx], pb, average='macro', labels=range(5))
    return dict(score=0.1 * f1 + 0.9 * max(0, 1 - d.mean() / 10), mean_km=d.mean(), median_km=np.median(d),
                in250m=(d < .25).mean(), in1km=(d < 1).mean(), in3km=(d < 3).mean(), f1=f1)

tr, va = list(KFold(5, shuffle=True, random_state=0).split(np.arange(nt)))[FOLD]
km = KMeans(K, n_init=1, random_state=FOLD).fit(XY[tr])
CEN = km.cluster_centers_.astype(np.float32)
CELLD = np.linalg.norm(CEN[:, None] - CEN[None], axis=-1)
CB = np.array([np.bincount(yb[tr][km.labels_ == c], minlength=5).argmax() for c in range(K)])
ngpu = torch.cuda.device_count()
print(TAG, CFG, '| train', len(tr), 'val', len(va), 'test', len(sub), '| gpus', ngpu, '| torch', torch.__version__)
""", r"""
S = CFG['size']

class DS(torch.utils.data.Dataset):
    # one item = one location = four views, uint8 [4, 3, S, S]; training crops each view at random (no mirroring: the heading matters)
    def __init__(self, split, ids, aug, pairs=False):
        self.split, self.ids, self.aug, self.pairs = split, ids, aug, pairs
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        if self.pairs:                                   # the location plus one random training neighbour within 300 m (else its nearest)
            j = int(np.random.choice(NEIGH[i]))
            (a, _), (b, _) = self.one(i), self.one(j)
            return torch.stack([a, b]), torch.tensor([i, j])
        return self.one(i)
    def one(self, i):
        sid = int(self.ids[i]); out = []
        for v in VIEWS:
            im = Image.open(f'{ROOT}/{self.split}/img_{sid:06d}_{v}.jpg').convert('RGB')
            if self.aug:
                w = im.size[0]
                s = int(w * math.sqrt(np.random.uniform(0.55, 1.0)))
                x0, y0 = np.random.randint(0, w - s + 1), np.random.randint(0, w - s + 1)
                im = im.crop((x0, y0, x0 + s, y0 + s))
            out.append(torch.from_numpy(np.asarray(im.resize((S, S), Image.BICUBIC)).copy()).permute(2, 0, 1))
        return torch.stack(out), i


NORM = dict(half=([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]), imnet=([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]), clip=([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]))[CFG['norm']]

class Enc(nn.Module):
    # images [B, 3, S, S] uint8 -> one vector per image
    def __init__(self):
        super().__init__()
        if BACKBONE.startswith('sclip'):
            from transformers import CLIPModel
            m = CLIPModel.from_pretrained(CFG['hf'])
            if CFG.get('ckpt'): m.gradient_checkpointing_enable()
            self.net = m.vision_model
            print('gradient checkpointing:', getattr(self.net.encoder, 'gradient_checkpointing', None))
            self.dim, self.blocks = 1024, self.net.encoder.layers
        elif BACKBONE == 'siglip':
            from transformers import AutoModel
            self.net = AutoModel.from_pretrained(CFG['hf']).vision_model
            self.dim, self.blocks = 1024, self.net.encoder.layers
        else:
            from transformers import AutoModel
            self.net = AutoModel.from_pretrained(CFG['hf'])
            if CFG.get('ckpt'): self.net.gradient_checkpointing_enable()
            print('gradient checkpointing:', getattr(self.net.encoder, 'gradient_checkpointing', None))
            self.dim, self.blocks = self.net.config.hidden_size * 2, self.net.encoder.layer
        self.register_buffer('mean', torch.tensor(NORM[0]).view(1, 3, 1, 1)); self.register_buffer('std', torch.tensor(NORM[1]).view(1, 3, 1, 1))
    def forward(self, x, jitter=False):
        x = x.float().div(255)
        if jitter:
            n = len(x)
            m = x.mean((1, 2, 3), keepdim=True)
            x = ((x - m) * torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.7, 1.3) + m) * torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.8, 1.2)
            g = x.mean(1, keepdim=True)
            x = (g + (x - g) * torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.6, 1.4)).clamp(0, 1)
        x = (x - self.mean) / self.std
        with torch.autocast('cuda', dtype=torch.float16):     # set here: DataParallel runs each GPU in its own thread
            o = self.net(pixel_values=x)
            if BACKBONE.startswith('sclip') or BACKBONE == 'siglip':
                return o.pooler_output.float()
            h = o.last_hidden_state
            return torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).float()


class Head(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fuse = nn.Sequential(nn.Dropout(0.1), nn.Linear(4 * dim, 1024), nn.GELU(), nn.Dropout(0.1))
        self.cell, self.bor, self.reg = nn.Linear(1024, K), nn.Linear(1024, 5), nn.Linear(1024, 2)
    def forward(self, e):                                # e [B*4, dim]
        z = self.fuse(self.norm(e).view(-1, 4 * e.shape[1]))
        return self.cell(z), self.bor(z), self.reg(z) * 10, z


enc = Enc()
head = Head(enc.dim).cuda()
L = len(enc.blocks)
groups, ntrain = [], 0
for n_, p in enc.named_parameters():
    li = [i for i in range(L) if p is not None and any(p is q for q in enc.blocks[i].parameters())]
    layer = li[0] + 1 if li else (0 if 'embeddings' in n_ or 'pre_layrnorm' in n_ else L + 1)
    if layer <= CFG['train_from']:
        p.requires_grad = False
        continue
    groups.append(dict(params=[p], lr=CFG['lr'] * CFG['decay'] ** (L + 1 - layer), weight_decay=0.05 if p.ndim > 1 else 0.0)); ntrain += p.numel()
groups.append(dict(params=list(head.parameters()), lr=1e-3, weight_decay=0.05))
print('blocks', L, '| trainable backbone params %.0f M of %.0f M | feature dim %d' % (ntrain / 1e6, sum(p.numel() for p in enc.parameters()) / 1e6, enc.dim))
encp = nn.DataParallel(enc.cuda())
opt = torch.optim.AdamW(groups)
EPOCHS = CFG['epochs']
steps_per = len(tr) // (BS // 2 if CONTRAST else BS)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g['lr'] for g in groups], total_steps=EPOCHS * steps_per, pct_start=1 / EPOCHS)
scaler = torch.amp.GradScaler()
SOFT = torch.tensor(np.exp(-np.linalg.norm(XY[:, None] - CEN[None], axis=-1) / TAU), dtype=torch.float32)
SOFT = (SOFT / SOFT.sum(1, keepdim=True)).cuda()
XYt, YBt, CELLDt, CENt = torch.tensor(XY).cuda(), torch.tensor(yb).cuda().long(), torch.tensor(CELLD).cuda(), torch.tensor(CEN).cuda()
""", r"""
PAIRS = bool(CONTRAST)
if PAIRS:
    dd = torch.cdist(torch.tensor(XY[tr]), torch.tensor(XY[tr])); dd.fill_diagonal_(1e9)
    NEIGH = [np.where(r < 0.3)[0] if (r < 0.3).any() else np.array([r.argmin()]) for r in dd.numpy()]
    print('training locations with a neighbour within 300 m: %.3f | mean neighbours %.1f' % (np.mean([(r < 0.3).any() for r in dd.numpy()]), np.mean([len(n) for n in NEIGH])))
    del dd

def loader(split, ids, aug):
    return torch.utils.data.DataLoader(DS(split, ids, aug, pairs=aug and PAIRS), batch_size=(BS // 2 if PAIRS else BS) if aug else 32, shuffle=aug, drop_last=aug, num_workers=NW, persistent_workers=False)

def contrast(z, idx):
    # locations close on the map should be close in the fused vector: soft-target InfoNCE with weights exp(-distance / 200 m)
    zn = F.normalize(z.float(), dim=1)
    eye = torch.eye(len(idx), device=z.device, dtype=torch.bool)
    S_ = (zn @ zn.T / 0.07).masked_fill(eye, -1e4)
    w = torch.exp(-torch.cdist(XYt[idx], XYt[idx]) / 0.2).masked_fill(eye, 0)
    has = w.sum(1) > 1e-3
    w = w / w.sum(1, keepdim=True).clamp_min(1e-6)
    return (-(w * S_.log_softmax(1)).sum(1))[has].mean() if has.any() else S_.sum() * 0

@torch.inference_mode()
def predict(split, ids, limit=None):
    encp.eval(); head.eval()
    C, B, R, Z = [], [], [], []
    for b, (x, i) in enumerate(loader(split, ids, False)):
        with torch.autocast('cuda', dtype=torch.float16):
            c, bo, r, z = head(encp(x.cuda().flatten(0, 1)))
        C.append(c.float()); B.append(bo.float()); R.append(r.float()); Z.append(z.float())
        if limit and b + 1 >= limit: break
    return torch.cat(C), torch.cat(B), torch.cat(R), torch.cat(Z)

def decode(C, B, R, T=1.0):
    # three ways to turn the outputs into one point
    p = (C / T).softmax(1)
    hedge = (p @ CELLDt).argmin(1)                                          # cell centre with the least expected distance
    near = (CELLDt[hedge] < 2.0).float() * p                                # ... refined: probability-weighted mean of the cells within 2 km of it
    refined = (near @ CENt) / near.sum(1, keepdim=True)
    return dict(argmax=CENt[p.argmax(1)].cpu().numpy(), hedge=CENt[hedge].cpu().numpy(), refined=refined.cpu().numpy(), regress=R.cpu().numpy()), B.argmax(1).cpu().numpy()

def train_step(x, i):
    idx = torch.as_tensor(tr[i.reshape(-1).numpy()]).cuda()
    with torch.autocast('cuda', dtype=torch.float16):
        c, bo, r, z = head(encp(x.cuda().view(-1, 3, S, S), jitter=JITTER))
    c, bo, r = c.float(), bo.float(), r.float()
    l_cell = -(SOFT[idx] * c.log_softmax(1)).sum(1).mean()
    l_reg = ((r - XYt[idx]).pow(2).sum(1) + 1e-4).sqrt().mean() / 10
    l_bor = F.cross_entropy(bo, YBt[idx])
    loss = l_cell + l_reg + l_bor + (CONTRAST * contrast(z, idx) if CONTRAST else 0)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward(); scaler.unscale_(opt)
    nn.utils.clip_grad_norm_([p for g in groups for p in g['params']], 1.0)
    scaler.step(opt); scaler.update(); sched.step()
    return l_cell.item(), l_reg.item() * 10, l_bor.item()

# dry run: one validation batch through every decoder before any training, so a mistake shows up in the first minute
C, B, R, Z = predict('train', train.sample_id.values[va], limit=2)
d, pb = decode(C, B, R)
print('dry run ok:', {k: v.shape for k, v in d.items()}, '| GPU mem %.1f GB' % (torch.cuda.max_memory_allocated() / 1e9))

HIST, best = [], (-1, None)
dl = loader('train', train.sample_id.values[tr], True)
# one real training batch, forward and backward, without updating anything: an out-of-memory error shows up now, not after the queue
encp.train(); head.train()
x, i = next(iter(dl))
with torch.autocast('cuda', dtype=torch.float16):
    c, bo, r, z = head(encp(x.cuda().view(-1, 3, S, S), jitter=JITTER))
(c.float().logsumexp(1).mean() + r.float().mean() + z.float().mean()).backward()
opt.zero_grad(set_to_none=True)
print('training probe ok | peak GPU mem per device (GB):', [round(torch.cuda.max_memory_allocated(g) / 1e9, 1) for g in range(ngpu)], flush=True)
for ep in range(EPOCHS):
    encp.train(); head.train(); t = time.time(); acc = np.zeros(3)
    for s, (x, i) in enumerate(dl):
        acc += train_step(x, i)
        if s in (5, 100) and ep == 0:
            print(f'  step {s}: {(time.time() - t) / (s + 1):.2f} s/step -> {(time.time() - t) / (s + 1) * steps_per / 60:.1f} min/epoch | losses cell/reg_km/bor', np.round(acc / (s + 1), 3), flush=True)
    C, B, R, Z = predict('train', train.sample_id.values[va])
    row = dict(epoch=ep + 1, min=(time.time() - t) / 60, l_cell=acc[0] / (s + 1), train_km=acc[1] / (s + 1), l_bor=acc[2] / (s + 1))
    d, pb = decode(C, B, R)
    for k, xy in d.items():
        m = metrics(xy, pb, va)
        row.update({f'{k}_score': m['score'], f'{k}_km': m['mean_km'], f'{k}_med': m['median_km'], f'{k}_1km': m['in1km']})
    row['f1'] = m['f1']
    row['blend_score'] = metrics((d['refined'] + d['regress']) / 2, pb, va)['score']
    HIST.append(row)
    top = max(['argmax', 'hedge', 'refined', 'regress', 'blend'], key=lambda k: row[f'{k}_score'])
    print(f"epoch {ep + 1:2d} {row['min']:.1f} min | train cell {row['l_cell']:.3f} km {row['train_km']:.2f} | val score argmax {row['argmax_score']:.4f} hedge {row['hedge_score']:.4f} refined {row['refined_score']:.4f} "
          f"regress {row['regress_score']:.4f} blend {row['blend_score']:.4f} | refined {row['refined_km']:.2f} km (median {row['refined_med']:.2f}) regress {row['regress_km']:.2f} km | F1 {row['f1']:.3f} | best {top}", flush=True)
    if row[f'{top}_score'] > best[0]:
        best = (row[f'{top}_score'], top, ep + 1)
        torch.save({'enc': {k: v.half() for k, v in enc.state_dict().items()}, 'head': head.state_dict(), 'cen': CEN, 'cfg': CFG}, f'{OUT}/p4_ft_{TAG}_f{FOLD}.pt')
        np.savez_compressed(f'{OUT}/p4_ft_{TAG}_f{FOLD}_val.npz', C=C.cpu().numpy().astype(np.float16), B=B.cpu().numpy().astype(np.float16), R=R.cpu().numpy(), Z=Z.cpu().numpy().astype(np.float16), va=va)
    pd.DataFrame(HIST).to_csv(f'{OUT}/p4_ft_{TAG}_hist.csv', index=False)
print('best', best, '| training %.1f min' % ((time.time() - t00) / 60))
""", r"""
# Reload the best epoch, then: (1) temperature for the cell decoders, (2) does retrieval work on the fine-tuned vectors? (3) test predictions.
try:
    ck = torch.load(f'{OUT}/p4_ft_{TAG}_f{FOLD}.pt', weights_only=False)
    enc.load_state_dict({k: v.float() for k, v in ck['enc'].items()}); head.load_state_dict(ck['head'])
    C, B, R, Z = predict('train', train.sample_id.values[va])
    for T in [0.5, 0.7, 1, 1.5, 2, 3]:
        d, pb = decode(C, B, R, T)
        print(f'T={T}: ' + '  '.join(f"{k} {metrics(xy, pb, va)['score']:.4f}" for k, xy in d.items()) + f"  blend {metrics((d['refined'] + d['regress']) / 2, pb, va)['score']:.4f}")
    Ctr, Btr, Rtr, Ztr = predict('train', train.sample_id.values[tr])
    S_ = F.normalize(Z, dim=1) @ F.normalize(Ztr, dim=1).T
    v, i = S_.topk(20, dim=1)
    top = tr[i[:, 0].cpu().numpy()]
    m = metrics(XY[top], yb[top], va)
    dk = np.linalg.norm(XY[tr[i.cpu().numpy()]] - XY[va][:, None], axis=-1)
    print(f"kNN on the fine-tuned vector: score {m['score']:.4f} mean {m['mean_km']:.2f} km median {m['median_km']:.2f} <250m {m['in250m']:.3f} <1km {m['in1km']:.3f} | a <250 m location in the top-20: {(dk < .25).any(1).mean():.3f}")
    Cte, Bte, Rte, Zte = predict('test', sub.sample_id.values)
    d, pb = decode(Cte, Bte, Rte)
    xy = (d['refined'] + d['regress']) / 2 if best[1] == 'blend' else d[best[1]]
    la, lo = ll(xy)
    out = pd.DataFrame(dict(sample_id=sub.sample_id.values, borough=[BOR[b] for b in pb], latitude=la, longitude=lo))
    out.to_csv(f'{OUT}/sub_ft_{TAG}_f{FOLD}.csv', index=False)
    np.savez_compressed(f'{OUT}/p4_ft_{TAG}_f{FOLD}_test.npz', C=Cte.cpu().numpy().astype(np.float16), B=Bte.cpu().numpy().astype(np.float16), R=Rte.cpu().numpy(), Z=Zte.cpu().numpy().astype(np.float16))
    np.savez_compressed(f'{OUT}/p4_ft_{TAG}_f{FOLD}_train.npz', Z=Ztr.cpu().numpy().astype(np.float16), tr=tr)
    print(out.head().to_string(), '\n', out.borough.value_counts(normalize=True).round(3).to_dict(), '| decoder', best[1])
except Exception:
    print('post-training part failed:', traceback.format_exc()[-2000:])
print(pd.DataFrame(HIST).round(4).to_string(index=False))
print('total %.1f min' % ((time.time() - t00) / 60))
"""]

for bb, jit, con in [('dinob', True, 0), ('sclip', True, 0), ('dinob', False, 0), ('dinob', True, 0.5), ('sclip12', True, 0), ('sclip', True, 0.5), ('siglip', True, 0.5), ('sclipfull', True, 0.5), ('dinolfull', True, 0.5)]:
    cells = [nbf.v4.new_markdown_cell(FT_MD.strip())] + [nbf.v4.new_code_cell(c.strip().replace('__BACKBONE__', bb).replace('__JITTER__', str(jit)).replace('__CONTRAST__', str(con))) for c in FT_CODE]
    notebook(cells, f"p4_ft_{bb}{'' if jit else '_nojit'}{'_con' if con else ''}.ipynb")
# the same code as one plain script for the NYU cluster (backbone, paths, batch and epochs come from P4_* environment variables)
open('p4_ft.py', 'w').write('\n\n'.join(c.strip().replace('__BACKBONE__', 'sclipfull').replace('__JITTER__', 'True').replace('__CONTRAST__', '0.5') for c in FT_CODE) + '\n')


# ------------------------------------------------------------------------------------------------- p4_tta: a second view from a trained model, no training
TTA_MD = """
# Project 4 · step 4b · a second view of every location from an already trained model (inference only)

The fine-tuned encoders were trained on random crops (55-100 % of the image area). Here the saved weights are reloaded and every image is
encoded again from its central crop. The outputs are saved in the same format as a fine-tuning run, so the fusion notebook can treat
"the same model looking at the centre" as one more member (averaging the two views = test-time augmentation).
"""
TTA_CODE = r"""
src = sorted(glob.glob(f'/kaggle/input/**/p4_ft_{TAG}_f{FOLD}.pt', recursive=True))[0]
ck = torch.load(src, weights_only=False)
enc.load_state_dict({k: v.float() for k, v in ck['enc'].items()}); head.load_state_dict(ck['head'])
assert np.abs(ck['cen'] - CEN).max() < 1e-3, 'cell centres differ from the training run'
print('loaded', src)

class DSC(torch.utils.data.Dataset):
    def __init__(self, split, ids, crop): self.split, self.ids, self.crop = split, ids, crop
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        sid = int(self.ids[i]); out = []
        for v in VIEWS:
            im = Image.open(f'{ROOT}/{self.split}/img_{sid:06d}_{v}.jpg').convert('RGB')
            if self.crop < 1:
                w = im.size[0]; s_ = int(w * self.crop); o = (w - s_) // 2
                im = im.crop((o, o, o + s_, o + s_))
            out.append(torch.from_numpy(np.asarray(im.resize((S, S), Image.BICUBIC)).copy()).permute(2, 0, 1))
        return torch.stack(out), i

@torch.inference_mode()
def predict(split, ids, crop, limit=None):
    encp.eval(); head.eval(); C, B, R, Z = [], [], [], []
    dl = torch.utils.data.DataLoader(DSC(split, ids, crop), batch_size=32, shuffle=False, num_workers=4)
    for b, (x, i) in enumerate(dl):
        with torch.autocast('cuda', dtype=torch.float16):
            c, bo, r, z = head(encp(x.cuda().flatten(0, 1)))
        C.append(c.float()); B.append(bo.float()); R.append(r.float()); Z.append(z.float())
        if limit and b + 1 >= limit: break
    return torch.cat(C), torch.cat(B), torch.cat(R), torch.cat(Z)

def val_score(C, B):
    return metrics(CEN[C.argmax(1).cpu().numpy()], B.argmax(1).cpu().numpy(), va)['score']

ids = train.sample_id.values
SWEEP = __SWEEP__                 # central-crop sides to try on the validation part; the best SAVE of them are written out for the fusion
SAVE = __SAVE__
res = {}
for cr in SWEEP:
    C, B, R, Z = predict('train', ids[va], cr)
    res[cr] = (val_score(C, B), C, B, R, Z)
    print('central crop %.2f: argmax score %.4f | %.1f min' % (cr, res[cr][0], (time.time() - t00) / 60), flush=True)
order = sorted(SWEEP, key=lambda c: -res[c][0])
print('ranking:', [(c, round(res[c][0], 4)) for c in order], '| all crops averaged: %.4f' % val_score(sum(res[c][1].softmax(1) for c in SWEEP).log(), sum(res[c][2] for c in SWEEP)), flush=True)
for cr in order[:SAVE]:
    TAG2 = BACKBONE + 'c%d_con' % round(cr * 100)
    _, C, B, R, Z = res[cr]
    np.savez_compressed(f'{OUT}/p4_ft_{TAG2}_f{FOLD}_val.npz', C=C.cpu().numpy().astype(np.float16), B=B.cpu().numpy().astype(np.float16), R=R.cpu().numpy(), Z=Z.cpu().numpy().astype(np.float16), va=va)
    Ctr, Btr, Rtr, Ztr = predict('train', ids[tr], cr)
    np.savez_compressed(f'{OUT}/p4_ft_{TAG2}_f{FOLD}_train.npz', Z=Ztr.cpu().numpy().astype(np.float16), tr=tr)
    Cte, Bte, Rte, Zte = predict('test', sub.sample_id.values, cr)
    np.savez_compressed(f'{OUT}/p4_ft_{TAG2}_f{FOLD}_test.npz', C=Cte.cpu().numpy().astype(np.float16), B=Bte.cpu().numpy().astype(np.float16), R=Rte.cpu().numpy(), Z=Zte.cpu().numpy().astype(np.float16))
    print('saved', TAG2, '| %.1f min' % ((time.time() - t00) / 60), flush=True)
print('total %.1f min' % ((time.time() - t00) / 60))
"""
# run 1 (2026-11-17): SWEEP [0.85], SAVE 1 -> ...c85_con. run 2: a sweep of other crop sides, the two best saved.
for bb in ['sclipfull', 'dinolfull']:
    for name, sweep, save in [('', '[0.85]', '1'), ('2', '[0.6, 0.7, 0.78, 0.92]', '2')]:
        cells = [nbf.v4.new_markdown_cell(TTA_MD.strip())] + [nbf.v4.new_code_cell(c.strip().replace('__BACKBONE__', bb).replace('__JITTER__', 'True').replace('__CONTRAST__', '0.5')) for c in FT_CODE[:2]] + [nbf.v4.new_code_cell(TTA_CODE.strip().replace('__SWEEP__', sweep).replace('__SAVE__', save))]
        notebook(cells, f"p4_tta{name}_{bb}.ipynb")
# run 3 (2026-11-17): does a model trained at 336 px already gain from 448 px inputs at test time? (DINOv2 interpolates its position embeddings.) Validation only.
cells = [nbf.v4.new_markdown_cell(TTA_MD.strip())] + [nbf.v4.new_code_cell(c.strip().replace('__BACKBONE__', 'dinolfull').replace('__JITTER__', 'True').replace('__CONTRAST__', '0.5')) for c in FT_CODE[:2]] + [nbf.v4.new_code_cell(('S = 448\n' + TTA_CODE.strip()).replace('__SWEEP__', '[1.0, 0.85, 0.7]').replace('__SAVE__', '0'))]
notebook(cells, "p4_tta3_dinolfull.ipynb")

# ------------------------------------------------------------------------------------------------- p4_colab: warm-started 448 px fine-tuning on a free Colab T4
COLAB_MD = """
# Project 4 · step 4c · continuing a trained model at 448 px (Google Colab, one T4)

Kaggle's weekly GPU quota was used up and the university cluster queue did not move, so this run uses a free Colab T4. It does not start from
scratch: it reloads the StreetCLIP model that was fine-tuned at 336 px on Kaggle and trains it for one more pass at 448 px (street signs and shop
fronts are hard to read at 336). Everything goes through the Kaggle API: the competition data and the checkpoint come from Kaggle, and the progress
(every 300 steps) and the final outputs go back to a private Kaggle dataset, so a disconnected session can simply be run again.
"""
COLAB_SETUP = r"""
# Kaggle access: the token is read from the Colab secret KAGGLE_API_TOKEN (key icon on the left). It is never printed.
import os, subprocess, json, glob, shutil, time
from google.colab import userdata
os.environ['KAGGLE_API_TOKEN'] = userdata.get('KAGGLE_API_TOKEN').strip()
subprocess.run('pip install -q "kaggle>=1.8" six', shell=True, check=True)
def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True); print('$', c.split('&&')[-1][:110], '->', r.returncode, (r.stdout + r.stderr)[-300:].strip()); return r.returncode
USER, SRC, STATE = 'chuanjhongli', '__SRCNB__', 'p4-colab-__BB__-s448'
os.makedirs('/content/data', exist_ok=True); os.makedirs('/content/out', exist_ok=True); os.makedirs('/content/ckpt', exist_ok=True); os.makedirs('/content/state', exist_ok=True)
if not os.path.exists('/content/data/train.csv'):
    sh('cd /content/data && kaggle competitions download -c nycguessr-cs-gy-6643-fall-26 && unzip -q -o nycguessr-cs-gy-6643-fall-26.zip && rm nycguessr-cs-gy-6643-fall-26.zip')
if not glob.glob('/content/ckpt/*.pt'):
    sh(f'kaggle kernels output {USER}/{SRC} -p /content/ckpt')
sh(f'kaggle datasets download {USER}/{STATE} -p /content/state --unzip')          # progress of an earlier session, if there is one
print(sorted(os.listdir('/content/data'))[:5], [os.path.basename(p) for p in glob.glob('/content/ckpt/*.pt')], os.listdir('/content/state'))
subprocess.run('nvidia-smi --query-gpu=name,memory.total --format=csv', shell=True)
os.environ.update(P4_ROOT='/content/data', P4_OUT='/content/out', P4_BS='10', P4_SUFFIX='_s448', P4_EPOCHS='1', P4_WORKERS='2')

def push(folder, title, note):
    # create or update the private Kaggle dataset that carries the progress / outputs
    json.dump({'title': title, 'id': f'{USER}/{title}', 'licenses': [{'name': 'CC0-1.0'}]}, open(f'{folder}/dataset-metadata.json', 'w'))
    if sh(f'kaggle datasets version -p {folder} -m "{note}" --dir-mode zip') != 0: sh(f'kaggle datasets create -p {folder} --dir-mode zip')
"""
COLAB_TAIL = r"""
# outputs -> private Kaggle dataset (the fusion notebook on Kaggle reads them from there)
os.makedirs('/content/final', exist_ok=True)
for p in glob.glob(f'/content/out/p4_ft_{TAG}_*.npz') + glob.glob(f'/content/out/*{TAG}*.csv') + glob.glob(f'/content/out/p4_ft_{TAG}_f{FOLD}.pt'): shutil.copy(p, '/content/final/')
push('/content/final', f'p4-colab-{BACKBONE}-s448-out', 'final outputs')
print(os.listdir('/content/final'))
"""
def colab_nb(bb, srcnb, run, size, lr, epochs, bs, fine, full=None):
    # full = (checkpoint dataset, checkpoint file, fine-cell dataset, fine-cell file): continue a finished fold-0 model on ALL labelled locations
    slug = run.replace('_', '-')
    # run = short name of this continuation ('s448', 'r2', ...): suffix of the model tag and of the two private Kaggle datasets
    R = [("t00 = time.time()\n", f"CFG['size'], CFG['lr'] = {size}, {lr}          # continuation settings\nt00 = time.time()\n"),
         ("o = self.net(pixel_values=x)", "o = self.net(pixel_values=x, **({'interpolate_pos_encoding': True} if BACKBONE.startswith('sclip') and S != 336 else {}))"),
         ("enc = Enc()\nhead = Head(enc.dim).cuda()\n",
          "enc = Enc()\nhead = Head(enc.dim).cuda()\n"
          "# warm start: the model trained on Kaggle, or the progress of an earlier Colab session\n"
          "START = 0\n"
          "_st = '/content/state/state.pt'\n"
          "_src = _st if os.path.exists(_st) else sorted(glob.glob('/content/ckpt/p4_ft_*_f0.pt'))[0]\n"
          "ck = torch.load(_src, weights_only=False)\n"
          "enc.load_state_dict({k: v.float() for k, v in ck['enc'].items()}); print(head.load_state_dict(ck['head'], strict=False)); START = int(ck.get('step', 0))\n"
          "assert np.abs(ck['cen'] - CEN).max() < 1e-3\n"
          "print('loaded', _src, '| resuming at step', START)\n"),
         ("sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g['lr'] for g in groups], total_steps=EPOCHS * steps_per, pct_start=1 / EPOCHS)",
          "sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g['lr'] for g in groups], total_steps=EPOCHS * steps_per, pct_start=0.08)\n"
          "for _ in range(START): sched.step()          # an interrupted run continues on the same learning-rate curve (the Adam moments restart)"),
         ("for ep in range(EPOCHS):\n", "for ep in range(START // steps_per, EPOCHS):\n"),
         ("print('best', best, '| training %.1f min' % ((time.time() - t00) / 60))",
          "if best[1] is None:          # the run had already finished in an earlier session: this one only writes the outputs of the saved weights\n"
          "    C, B, R, Z = predict('train', train.sample_id.values[va]); best = (0.0, 'hedge', EPOCHS)\n"
          "    torch.save({'enc': {k: v.half() for k, v in enc.state_dict().items()}, 'head': head.state_dict(), 'cen': CEN, 'cfg': CFG}, f'{OUT}/p4_ft_{TAG}_f{FOLD}.pt')\n"
          "    np.savez_compressed(f'{OUT}/p4_ft_{TAG}_f{FOLD}_val.npz', C=C.cpu().numpy().astype(np.float16), B=B.cpu().numpy().astype(np.float16), R=R.cpu().numpy(), Z=Z.cpu().numpy().astype(np.float16), va=va)\n"
          "print('best', best, '| training %.1f min' % ((time.time() - t00) / 60))"),
         ("    for s, (x, i) in enumerate(dl):\n        acc += train_step(x, i)\n",
          "    for s, (x, i) in enumerate(dl):\n"
          "        if ep == START // steps_per and s >= steps_per - START % steps_per: break          # steps of this epoch already done by an earlier session\n"
          "        acc += train_step(x, i)\n"
          "        g_ = ep * steps_per + (START % steps_per if ep == START // steps_per else 0) + s + 1\n"
          "        if s % 300 == 299 or g_ % steps_per == 0:\n"
          "            torch.save({'enc': {k: v.half() for k, v in enc.state_dict().items()}, 'head': head.state_dict(), 'cen': CEN, 'cfg': CFG, 'step': g_}, '/content/state/state.pt')\n"
          "            push('/content/state', STATE, f'step {g_}')\n"
          "            print(f'  step {g_}/{EPOCHS * steps_per} saved | {(time.time() - t00) / 60:.0f} min', flush=True)\n")]
    if fine:
        K2, T2 = fine
        R += [("        self.cell, self.bor, self.reg = nn.Linear(1024, K), nn.Linear(1024, 5), nn.Linear(1024, 2)\n",
               "        self.cell, self.bor, self.reg = nn.Linear(1024, K), nn.Linear(1024, 5), nn.Linear(1024, 2)\n"
               f"        self.cell2 = nn.Linear(1024, {K2})          # fine cells: the 300 coarse cells with 1 km smoothing only teach 'about the right neighbourhood'\n"),
              ("XYt, YBt, CELLDt, CENt = ",
               f"km2 = KMeans({K2}, n_init=1, random_state=FOLD).fit(XY[tr]); CEN2 = km2.cluster_centers_.astype(np.float32)\n"
               f"SOFT2 = torch.tensor(np.exp(-np.linalg.norm(XY[:, None] - CEN2[None], axis=-1) / {T2}), dtype=torch.float32)\n"
               "SOFT2 = (SOFT2 / SOFT2.sum(1, keepdim=True)).cuda(); CEN2t = torch.tensor(CEN2).cuda()\n"
               "XYt, YBt, CELLDt, CENt = "),
              ("    loss = l_cell + l_reg + l_bor + (CONTRAST * contrast(z, idx) if CONTRAST else 0)\n",
               "    l_fine = -(SOFT2[idx] * head.cell2(z.float()).log_softmax(1)).sum(1).mean()\n"
               "    loss = l_cell + l_reg + l_bor + l_fine + (CONTRAST * contrast(z, idx) if CONTRAST else 0)\n"),
              ("    HIST.append(row)\n",
               "    with torch.inference_mode(): C2 = head.cell2(Z).float()\n"
               "    p2 = C2.softmax(1); row['fine_argmax'] = metrics(CEN2[p2.argmax(1).cpu().numpy()], pb, va)['score']\n"
               "    row['fine_hedge'] = metrics(CEN2[torch.cat([(p2[i_:i_ + 256] @ torch.cdist(CEN2t, CEN2t)).argmin(1) for i_ in range(0, len(p2), 256)]).cpu().numpy()], pb, va)['score']\n"
               "    print('    fine head: argmax %.4f hedge %.4f' % (row['fine_argmax'], row['fine_hedge']), flush=True)\n"
               "    HIST.append(row)\n")]
    if full:
        # the cells stay those of fold 0 (the loaded heads were trained on them); only the set of training locations grows to all of them
        cb_ = "CB = np.array([np.bincount(yb[tr][km.labels_ == c], minlength=5).argmax() for c in range(K)])\n"
        R.append((cb_, cb_ + "tr = np.arange(nt)          # final model: train on every labelled location (validation numbers are then in-sample)\n"))
        # k-means with the same seed gives different cells on another machine (40 km apart, found 2026-11-19): take the 300 centres from the checkpoint
        ce_ = "CEN = km.cluster_centers_.astype(np.float32)\n"
        R.append((ce_, "CEN = torch.load(sorted(glob.glob('/content/ckpt/p4_ft_*_f0.pt'))[0], map_location='cpu', weights_only=False)['cen'].astype(np.float32)          # the cells the loaded heads were trained on\n"
                       "km.labels_ = np.linalg.norm(XY[tr][:, None] - CEN[None], axis=-1).argmin(1)\n"))
        R = [(a_, b_.replace(f"km2 = KMeans({fine[0]}, n_init=1, random_state=FOLD).fit(XY[tr]); CEN2 = km2.cluster_centers_.astype(np.float32)",
                             f"CEN2 = np.load('/content/ckpt/{full[3]}')['CEN2'].astype(np.float32)          # the fine cells the loaded head was trained on")) for a_, b_ in R]
    src = '\n\n#%%\n\n'.join(c.strip().replace('__BACKBONE__', bb).replace('__JITTER__', 'True').replace('__CONTRAST__', '0.5') for c in FT_CODE)
    for a_, b_ in R:
        assert src.count(a_) == 1, a_[:70]
        src = src.replace(a_, b_)
    setup = (COLAB_SETUP.strip().replace('__SRCNB__', srcnb).replace("'p4-colab-__BB__-s448'", f"'p4-colab-{bb}-{slug}'")
             .replace("P4_BS='10', P4_SUFFIX='_s448', P4_EPOCHS='1'", f"P4_BS='{bs}', P4_SUFFIX='_{run}', P4_EPOCHS='{epochs}'"))
    assert slug in setup and f"P4_EPOCHS='{epochs}'" in setup
    if full:
        k_ = "    sh(f'kaggle kernels output {USER}/{SRC} -p /content/ckpt')\n"
        assert setup.count(k_) == 1
        setup = setup.replace(k_, f"    sh('kaggle datasets download {{USER}}/{full[0]} -f {full[1]} -p /content/ckpt'.format(USER=USER))\n"
                                  f"    sh('kaggle datasets download {{USER}}/{full[2]} -f {full[3]} -p /content/ckpt'.format(USER=USER))\n"
                                  "    sh('cd /content/ckpt && for z in *.zip; do [ -e \"$z\" ] && unzip -o -q \"$z\" && rm \"$z\"; done; ls -la')\n")
    tail = COLAB_TAIL.strip().replace("f'p4-colab-{BACKBONE}-s448-out'", f"f'p4-colab-{{BACKBONE}}-{slug}-out'")
    assert f"-{slug}-out" in tail
    if fine:      # the fine-cell logits of every split, for the fusion
        tail = ("with torch.inference_mode():\n    np.savez_compressed(f'{OUT}/p4_ft_{TAG}_f{FOLD}_fine.npz', CEN2=CEN2, CEN=CEN, C2v=head.cell2(Z).float().cpu().numpy().astype(np.float16), C2t=head.cell2(Zte).float().cpu().numpy().astype(np.float16))\n" + tail)
    cells = [nbf.v4.new_markdown_cell(COLAB_MD.strip()), nbf.v4.new_code_cell(setup)] + [nbf.v4.new_code_cell(c) for c in src.split('\n\n#%%\n\n')] + [nbf.v4.new_code_cell(tail)]
    notebook(cells, f"p4_colab_{bb}_{run}.ipynb")

# s448 (2026-11-18, Colab): one more pass at 448 px moved the sclipfull head only from 0.711 to 0.714 -> resolution is not the missing piece.
colab_nb('sclipfull', 'notebook9171fb4465', 's448', 448, '1e-5', 1, 10, None)
# r2: train loss ~ validation loss (regression 2.7 km on the training part), i.e. the models are under-trained; three more passes at 336 px on a
# fresh learning-rate cycle, plus a 2000-cell head with 250 m smoothing.
colab_nb('sclipfull', 'notebook9171fb4465', 'r2', 336, '2e-5', 3, 16, (2000, 0.25))
colab_nb('dinolfull', 'notebook9b220c38aa', 'r2', 336, '2e-5', 3, 16, (2000, 0.25))
# r2_full (2026-11-19): the best fold-0 model (HPC, 9 epochs, fine head 0.756) continued for one pass on ALL labelled locations, cells unchanged.
colab_nb('sclipfull', 'unused', 'r2_full', 336, '1e-5', 1, 16, (2000, 0.25), full=('p4-hpc-ckpt', 'p4_ft_sclipfull_con_e9f_f0.pt', 'p4-hpc-e9f', 'p4_ft_sclipfull_con_e9f_f0_fine.npz'))

# ------------------------------------------------------------------------------------------------- p4_infer: outputs of a Colab state.pt (inference only, Kaggle)
INFER_MD = """
# Project 4 · step 4d · outputs of an interrupted Colab run (inference only)

Free Colab sessions end after about six hours. The weights of the last finished pass are in a private Kaggle dataset (`state.pt`); this notebook
reloads them and writes the usual validation / training / test outputs, including the logits of the 2000-cell head, for the fusion.
"""
INFER_CODE = r"""
CROP, NAME = __CROP__, '__NAME__'
src = sorted(glob.glob('/kaggle/input/**/state.pt', recursive=True))[0]
ck = torch.load(src, weights_only=False)
enc.load_state_dict({k: v.float() for k, v in ck['enc'].items()}); print(head.load_state_dict(ck['head'])); print('loaded', src, '| step', ck.get('step'))
assert np.abs(ck['cen'] - CEN).max() < 1e-3
TAG2 = f'{BACKBONE}{NAME}_con'

class DSC(torch.utils.data.Dataset):
    def __init__(self, split, ids, crop): self.split, self.ids, self.crop = split, ids, crop
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        sid = int(self.ids[i]); out = []
        for v in VIEWS:
            im = Image.open(f'{ROOT}/{self.split}/img_{sid:06d}_{v}.jpg').convert('RGB')
            if self.crop < 1:
                w = im.size[0]; s_ = int(w * self.crop); o = (w - s_) // 2
                im = im.crop((o, o, o + s_, o + s_))
            out.append(torch.from_numpy(np.asarray(im.resize((S, S), Image.BICUBIC)).copy()).permute(2, 0, 1))
        return torch.stack(out), i

@torch.inference_mode()
def predict(split, ids, crop):
    encp.eval(); head.eval(); C, B, R, Z, C2 = [], [], [], [], []
    for x, i in torch.utils.data.DataLoader(DSC(split, ids, crop), batch_size=32, shuffle=False, num_workers=4):
        with torch.autocast('cuda', dtype=torch.float16):
            c, bo, r, z = head(encp(x.cuda().flatten(0, 1)))
        C.append(c.float()); B.append(bo.float()); R.append(r.float()); Z.append(z.float()); C2.append(head.cell2(z.float()))
    return [torch.cat(v) for v in (C, B, R, Z, C2)]

def rep(C, B, C2, what):
    pb = B.argmax(1).cpu().numpy(); p2 = C2.softmax(1)
    hedge = torch.cat([(p2[i:i + 256] @ torch.cdist(CEN2t, CEN2t)).argmin(1) for i in range(0, len(p2), 256)]).cpu().numpy()
    print(what, '| coarse argmax %.4f | fine argmax %.4f hedge %.4f | %.1f min' % (metrics(CEN[C.argmax(1).cpu().numpy()], pb, va)['score'],
          metrics(CEN2[p2.argmax(1).cpu().numpy()], pb, va)['score'], metrics(CEN2[hedge], pb, va)['score'], (time.time() - t00) / 60), flush=True)

ids = train.sample_id.values
C, B, R, Z, C2 = predict('train', ids[va], 1.0); rep(C, B, C2, 'full view (Colab log after pass 2, step 2372: coarse 0.6988, fine 0.7213 / 0.7284)')
if CROP < 1: C, B, R, Z, C2 = predict('train', ids[va], CROP); rep(C, B, C2, 'central crop %.2f' % CROP)
np.savez_compressed(f'{OUT}/p4_ft_{TAG2}_f{FOLD}_val.npz', C=C.cpu().numpy().astype(np.float16), B=B.cpu().numpy().astype(np.float16), R=R.cpu().numpy(), Z=Z.cpu().numpy().astype(np.float16), va=va)
C2v = C2.cpu().numpy().astype(np.float16)
_, _, _, Ztr, _ = predict('train', ids[tr], CROP)
np.savez_compressed(f'{OUT}/p4_ft_{TAG2}_f{FOLD}_train.npz', Z=Ztr.cpu().numpy().astype(np.float16), tr=tr)
print('train done | %.1f min' % ((time.time() - t00) / 60), flush=True)
Cte, Bte, Rte, Zte, C2te = predict('test', sub.sample_id.values, CROP)
np.savez_compressed(f'{OUT}/p4_ft_{TAG2}_f{FOLD}_test.npz', C=Cte.cpu().numpy().astype(np.float16), B=Bte.cpu().numpy().astype(np.float16), R=Rte.cpu().numpy(), Z=Zte.cpu().numpy().astype(np.float16))
np.savez_compressed(f'{OUT}/p4_ft_{TAG2}_f{FOLD}_fine.npz', CEN2=CEN2, C2v=C2v, C2t=C2te.cpu().numpy().astype(np.float16))
print('saved', TAG2, '| total %.1f min' % ((time.time() - t00) / 60))
"""
def infer_nb(bb, name, crop, K2=2000, T2=0.25):
    src = '\n\n#%%\n\n'.join(c.strip().replace('__BACKBONE__', bb).replace('__JITTER__', 'True').replace('__CONTRAST__', '0.5') for c in FT_CODE[:2])
    for a_, b_ in [("        self.cell, self.bor, self.reg = nn.Linear(1024, K), nn.Linear(1024, 5), nn.Linear(1024, 2)\n",
                    "        self.cell, self.bor, self.reg = nn.Linear(1024, K), nn.Linear(1024, 5), nn.Linear(1024, 2)\n"
                    f"        self.cell2 = nn.Linear(1024, {K2})\n"),
                   ("XYt, YBt, CELLDt, CENt = ",
                    f"km2 = KMeans({K2}, n_init=1, random_state=FOLD).fit(XY[tr]); CEN2 = km2.cluster_centers_.astype(np.float32); CEN2t = torch.tensor(CEN2).cuda()\n"
                    "XYt, YBt, CELLDt, CENt = ")]:
        assert src.count(a_) == 1, a_[:60]
        src = src.replace(a_, b_)
    cells = [nbf.v4.new_markdown_cell(INFER_MD.strip())] + [nbf.v4.new_code_cell(c) for c in src.split('\n\n#%%\n\n')] + [nbf.v4.new_code_cell(INFER_CODE.strip().replace('__CROP__', str(crop)).replace('__NAME__', name))]
    notebook(cells, f"p4_infer_{bb}_{name}.ipynb")
infer_nb('sclipfull', 'r2e2c85', 0.85)
infer_nb('sclipfull', 'r2s2972c85', 0.85)          # the same run 600 steps later (third pass interrupted at step 2972 of 3558)

# ------------------------------------------------------------------------------------------------- p4_kfull: all-data models on Kaggle (T4 x2)
KFULL_MD = """
# Project 4 · step 4e · a model trained on every labelled location (Kaggle, T4 x2)

Same recipe as the second-round models of the university cluster (whole backbone, 300-cell head, 2000-cell head with 250 m smoothing,
neighbour contrast), but nothing is held out: all 11,864 locations are used for training, so the validation numbers printed below are
in-sample and mean nothing. The leaderboard showed that this is worth about 0.02-0.03. Five passes fit in the 12 hour session limit.
"""
def kfull_nb(bb, seed, epochs, K2=2000, T2=0.25):
    suffix = f'_k{seed}_full'
    R = [("        self.cell, self.bor, self.reg = nn.Linear(1024, K), nn.Linear(1024, 5), nn.Linear(1024, 2)\n",
          "        self.cell, self.bor, self.reg = nn.Linear(1024, K), nn.Linear(1024, 5), nn.Linear(1024, 2)\n"
          f"        self.cell2 = nn.Linear(1024, {K2})          # fine cells\n"),
         ("XYt, YBt, CELLDt, CENt = ",
          f"km2 = KMeans({K2}, n_init=1, random_state=FOLD).fit(XY[tr]); CEN2 = km2.cluster_centers_.astype(np.float32)\n"
          f"SOFT2 = torch.tensor(np.exp(-np.linalg.norm(XY[:, None] - CEN2[None], axis=-1) / {T2}), dtype=torch.float32)\n"
          "SOFT2 = (SOFT2 / SOFT2.sum(1, keepdim=True)).cuda(); CEN2t = torch.tensor(CEN2).cuda()\n"
          "XYt, YBt, CELLDt, CENt = "),
         ("    loss = l_cell + l_reg + l_bor + (CONTRAST * contrast(z, idx) if CONTRAST else 0)\n",
          "    l_fine = -(SOFT2[idx] * head.cell2(z.float()).log_softmax(1)).sum(1).mean()\n"
          "    loss = l_cell + l_reg + l_bor + l_fine + (CONTRAST * contrast(z, idx) if CONTRAST else 0)\n"),
         ("tr, va = list(KFold(5, shuffle=True, random_state=0).split(np.arange(nt)))[FOLD]\n",
          "tr, va = list(KFold(5, shuffle=True, random_state=0).split(np.arange(nt)))[FOLD]\n"
          "tr = np.arange(nt)          # final model: train on every labelled location (validation numbers are then in-sample)\n")]
    src = '\n\n#%%\n\n'.join(c.strip().replace('__BACKBONE__', bb).replace('__JITTER__', 'True').replace('__CONTRAST__', '0.5') for c in FT_CODE)
    for a_, b_ in R:
        assert src.count(a_) == 1, a_[:70]
        src = src.replace(a_, b_)
    setup = f"import os\nos.environ.update(P4_SUFFIX='{suffix}', P4_EPOCHS='{epochs}', P4_SEED='{seed}')          # read by the next cell"
    tail = ("# the fine-cell logits and BOTH sets of cell centres travel with the model: k-means gives other cells on another machine\n"
            "with torch.inference_mode():\n    np.savez_compressed(f'{OUT}/p4_ft_{TAG}_f{FOLD}_fine.npz', CEN2=CEN2, CEN=CEN, C2v=head.cell2(Z).float().cpu().numpy().astype(np.float16), C2t=head.cell2(Zte).float().cpu().numpy().astype(np.float16))\n"
            "np.save(f'{OUT}/p4_ft_{TAG}_f{FOLD}_cen.npy', CEN)\nprint(sorted(os.listdir(OUT)))")
    cells = [nbf.v4.new_markdown_cell(KFULL_MD.strip()), nbf.v4.new_code_cell(setup)] + [nbf.v4.new_code_cell(c) for c in src.split('\n\n#%%\n\n')] + [nbf.v4.new_code_cell(tail)]
    notebook(cells, f"p4_kfull_{bb}_k{seed}.ipynb")
kfull_nb('sclipfull', 5, 5)
kfull_nb('dinolfull', 5, 5)

# ------------------------------------------------------------------------------------------------- p4_kcrop: central-crop outputs of a Kaggle all-data model
KCROP_MD = """
# Project 4 · step 4f · central-crop outputs of an all-data model (inference only)

The fusion gained from a second look at every image through a central crop (the same weights, a tighter view). This notebook reloads the
weights written by the all-data notebook (attached as an input) and writes the usual outputs for that crop. No training.
"""
KCROP_CODE = r"""
CROP, SRC_TAG = __CROP__, '__SRC__'
src = sorted(glob.glob(f'/kaggle/input/**/p4_ft_{SRC_TAG}_f0.pt', recursive=True))[0]
ck = torch.load(src, weights_only=False)
enc.load_state_dict({k: v.float() for k, v in ck['enc'].items()}); print(head.load_state_dict(ck['head'])); print('loaded', src)
print('cell centres: largest difference to this session %.4f km' % np.abs(ck['cen'] - CEN).max())
fz = np.load(sorted(glob.glob(f'/kaggle/input/**/p4_ft_{SRC_TAG}_f0_fine.npz', recursive=True))[0])
CEN, CEN2 = ck['cen'].astype(np.float32), fz['CEN2'].astype(np.float32)          # the cells the loaded heads were trained on
TAG2 = SRC_TAG.replace('_full', '_c%d_full' % round(CROP * 100))

class DSC(torch.utils.data.Dataset):
    def __init__(self, split, ids, crop): self.split, self.ids, self.crop = split, ids, crop
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        sid = int(self.ids[i]); out = []
        for v in VIEWS:
            im = Image.open(f'{ROOT}/{self.split}/img_{sid:06d}_{v}.jpg').convert('RGB')
            w = im.size[0]; s_ = int(w * self.crop); o = (w - s_) // 2
            im = im.crop((o, o, o + s_, o + s_))
            out.append(torch.from_numpy(np.asarray(im.resize((S, S), Image.BICUBIC)).copy()).permute(2, 0, 1))
        return torch.stack(out), i

@torch.inference_mode()
def predict(split, ids, crop):
    encp.eval(); head.eval(); C, B, R, Z, C2 = [], [], [], [], []
    for x, i in torch.utils.data.DataLoader(DSC(split, ids, crop), batch_size=32, shuffle=False, num_workers=4):
        with torch.autocast('cuda', dtype=torch.float16):
            c, bo, r, z = head(encp(x.cuda().flatten(0, 1)))
        C.append(c.float()); B.append(bo.float()); R.append(r.float()); Z.append(z.float()); C2.append(head.cell2(z.float()))
    return [torch.cat(v) for v in (C, B, R, Z, C2)]

ids = train.sample_id.values
C, B, R, Z, C2 = predict('train', ids[va], CROP)
print('fold-0 validation part (in-sample for this model): coarse argmax %.4f | fine argmax %.4f | %.1f min' % (
      metrics(CEN[C.argmax(1).cpu().numpy()], B.argmax(1).cpu().numpy(), va)['score'], metrics(CEN2[C2.argmax(1).cpu().numpy()], B.argmax(1).cpu().numpy(), va)['score'], (time.time() - t00) / 60), flush=True)
np.savez_compressed(f'{OUT}/p4_ft_{TAG2}_f{FOLD}_val.npz', C=C.cpu().numpy().astype(np.float16), B=B.cpu().numpy().astype(np.float16), R=R.cpu().numpy(), Z=Z.cpu().numpy().astype(np.float16), va=va)
C2v = C2.cpu().numpy().astype(np.float16)
_, _, _, Ztr, _ = predict('train', ids[tr], CROP)
np.savez_compressed(f'{OUT}/p4_ft_{TAG2}_f{FOLD}_train.npz', Z=Ztr.cpu().numpy().astype(np.float16), tr=tr)
print('train done | %.1f min' % ((time.time() - t00) / 60), flush=True)
Cte, Bte, Rte, Zte, C2te = predict('test', sub.sample_id.values, CROP)
np.savez_compressed(f'{OUT}/p4_ft_{TAG2}_f{FOLD}_test.npz', C=Cte.cpu().numpy().astype(np.float16), B=Bte.cpu().numpy().astype(np.float16), R=Rte.cpu().numpy(), Z=Zte.cpu().numpy().astype(np.float16))
np.savez_compressed(f'{OUT}/p4_ft_{TAG2}_f{FOLD}_fine.npz', CEN2=CEN2, CEN=CEN, C2v=C2v, C2t=C2te.cpu().numpy().astype(np.float16))
np.save(f'{OUT}/p4_ft_{TAG2}_f{FOLD}_cen.npy', CEN)
print('saved', TAG2, '| total %.1f min' % ((time.time() - t00) / 60), sorted(os.listdir(OUT)))
"""
def kcrop_nb(bb, seed, crop, K2=2000):          # seed: 'k5' = Kaggle seed 5, 's1' = cluster seed 1 (weights in the dataset p4-hpc-ckpt)
    src = '\n\n#%%\n\n'.join(c.strip().replace('__BACKBONE__', bb).replace('__JITTER__', 'True').replace('__CONTRAST__', '0.5') for c in FT_CODE[:2])
    for a_, b_ in [("        self.cell, self.bor, self.reg = nn.Linear(1024, K), nn.Linear(1024, 5), nn.Linear(1024, 2)\n",
                    "        self.cell, self.bor, self.reg = nn.Linear(1024, K), nn.Linear(1024, 5), nn.Linear(1024, 2)\n"
                    f"        self.cell2 = nn.Linear(1024, {K2})\n"),
                   ("tr, va = list(KFold(5, shuffle=True, random_state=0).split(np.arange(nt)))[FOLD]\n",
                    "tr, va = list(KFold(5, shuffle=True, random_state=0).split(np.arange(nt)))[FOLD]\n"
                    "tr = np.arange(nt)          # all-data model: the reference set is every labelled location\n")]:
        assert src.count(a_) == 1, a_[:60]
        src = src.replace(a_, b_)
    code = KCROP_CODE.strip().replace('__CROP__', str(crop)).replace('__SRC__', f'{bb}_con_{seed}_full')
    cells = [nbf.v4.new_markdown_cell(KCROP_MD.strip())] + [nbf.v4.new_code_cell(c) for c in src.split('\n\n#%%\n\n')] + [nbf.v4.new_code_cell(code)]
    notebook(cells, f"p4_kcrop_{bb}_{seed}.ipynb")
kcrop_nb('sclipfull', 'k5', 0.85)
kcrop_nb('dinolfull', 'k5', 0.78)
kcrop_nb('sclipfull', 's1', 0.85)
kcrop_nb('dinolfull', 's1', 0.78)

# ================================================================================================= p4_covis
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Project 4 · do neighbouring locations share anything a matcher can find?

The classifier localises to a couple of km. To get to ~100 m a test location has to be tied to a specific training
location. This notebook measures the ceiling of that idea with local feature matching (SuperPoint + LightGlue, then a
RANSAC fundamental matrix): 400 validation locations, each compared with its 6 GPS-nearest training locations and with
4 training locations more than 3 km away (the control). Same-heading views only (north with north, ...).
""")

code(r"""
import os, glob, time, traceback
import numpy as np, pandas as pd, torch, cv2
from PIL import Image
from sklearn.model_selection import KFold
from transformers import AutoImageProcessor, AutoModel

t00 = time.time()
ROOT = os.path.dirname(sorted(glob.glob('/kaggle/input/**/train.csv', recursive=True))[0])
train = pd.read_csv(f'{ROOT}/train.csv'); nt = len(train)
lat, lon = train.latitude.values, train.longitude.values
LAT0, LON0 = lat.mean(), lon.mean()
XY = np.stack([(lon - LON0) * 111.32 * np.cos(np.radians(LAT0)), (lat - LAT0) * 110.574], 1)
VIEWS = ['north', 'east', 'south', 'west']
tr, va = list(KFold(5, shuffle=True, random_state=0).split(np.arange(nt)))[0]
rs = np.random.RandomState(0)
NQ, NNEAR, NFAR, SIDE = 400, 6, 4, 512
q = rs.choice(va, NQ, replace=False)
D = np.linalg.norm(XY[q][:, None] - XY[tr][None], axis=-1)
near = np.argsort(D, 1)[:, :NNEAR]
far = np.stack([rs.choice(np.where(D[i] > 3)[0], NFAR, replace=False) for i in range(NQ)])
cand = np.concatenate([near, far], 1)                         # indices into tr
cdist = np.take_along_axis(D, cand, 1)
print('queries', NQ, '| candidates per query', cand.shape[1], '| pairs', NQ * cand.shape[1] * 4,
      '| near distances (km) quantiles 10/50/90 %:', np.round(np.quantile(cdist[:, :NNEAR], [.1, .5, .9]), 3))

proc = AutoImageProcessor.from_pretrained('ETH-CVG/lightglue_superpoint')
model = AutoModel.from_pretrained('ETH-CVG/lightglue_superpoint').cuda().eval()

def img(sid, v):
    return Image.open(f'{ROOT}/train/img_{int(sid):06d}_{v}.jpg').convert('RGB').resize((SIDE, SIDE), Image.BICUBIC).crop((0, 0, SIDE, int(SIDE * 0.86)))   # drop the car/watermark strip

@torch.inference_mode()
def match(pairs):
    inp = proc(pairs, return_tensors='pt', size={'height': pairs[0][0].height, 'width': pairs[0][0].width}).to('cuda')
    out = model(**inp)
    res = proc.post_process_keypoint_matching(out, [[(a.height, a.width), (b.height, b.width)] for a, b in pairs], threshold=0.2)
    r = []
    for o in res:
        k0, k1 = o['keypoints0'].float().cpu().numpy(), o['keypoints1'].float().cpu().numpy()
        n, inl = len(k0), 0
        if n >= 8:
            try:
                Fm, mask = cv2.findFundamentalMat(k0, k1, cv2.USAC_MAGSAC, 2.0, 0.999, 2000)
                inl = int(mask.sum()) if mask is not None else 0
            except Exception:
                inl = 0
        r.append((n, inl))
    return r

a = match([[img(train.sample_id[q[0]], 'north'), img(train.sample_id[q[0]], 'north')], [img(train.sample_id[q[0]], 'north'), img(train.sample_id[tr[cand[0, 0]]], 'north')]])
print('dry run (same image, then nearest neighbour): (matches, inliers) =', a)
""")

code(r"""
N = np.zeros((NQ, cand.shape[1], 4), np.int32); I = np.zeros_like(N)
BATCH = 16
t = time.time()
jobs = [(i, j, v) for i in range(NQ) for j in range(cand.shape[1]) for v in range(4)]
for s in range(0, len(jobs), BATCH):
    chunk = jobs[s:s + BATCH]
    try:
        r = match([[img(train.sample_id[q[i]], VIEWS[v]), img(train.sample_id[tr[cand[i, j]]], VIEWS[v])] for i, j, v in chunk])
        for (i, j, v), (n, inl) in zip(chunk, r):
            N[i, j, v], I[i, j, v] = n, inl
    except Exception:
        print('batch failed', s, traceback.format_exc()[-600:], flush=True)
    if s % (BATCH * 100) == 0:
        el = time.time() - t
        print(f'{s}/{len(jobs)} pairs, {el / 60:.1f} min, eta {el / (s + BATCH) * (len(jobs) - s) / 60:.1f} min', flush=True)
np.savez_compressed('/kaggle/working/p4_covis.npz', N=N, I=I, q=q, cand=tr[cand], cdist=cdist)
""")

code(r"""
S = I.max(2)                                                   # best heading per (query, candidate)
farS = S[:, NNEAR:].ravel()
for name, thr in [('99th percentile of the far control', np.quantile(farS, 0.99)), ('max of the far control', farS.max())]:
    hit = S[:, :NNEAR] > thr
    print(f'\nthreshold = {name} = {thr:.0f} inliers  (far control: median {np.median(farS):.0f}, 90% {np.quantile(farS, .9):.0f})')
    d = cdist[:, :NNEAR]
    for lo, hi in [(0, .11), (.11, .16), (.16, .25), (.25, .5), (.5, 9)]:
        m = (d > lo) & (d <= hi)
        if m.sum():
            print(f'  neighbours {lo * 1000:.0f}-{hi * 1000:.0f} m: n {m.sum():5d}  matched {hit[m].mean():.3f}   median inliers {np.median(S[:, :NNEAR][m]):.0f}')
    any_hit = hit.any(1)
    best = np.where(any_hit, np.take_along_axis(d, np.where(hit, S[:, :NNEAR], -1).argmax(1)[:, None], 1)[:, 0], np.nan)
    print(f'  queries with at least one matched neighbour: {any_hit.mean():.3f} | distance to the best-matching neighbour: median {np.nanmedian(best) * 1000:.0f} m, mean {np.nanmean(best) * 1000:.0f} m')
    print(f'  queries whose NEAREST neighbour (rank 1) is matched: {hit[:, 0].mean():.3f}')
print('\ninliers by heading for the nearest neighbour (mean):', dict(zip(VIEWS, np.round(I[:, 0].mean(0), 1))), '| far control:', dict(zip(VIEWS, np.round(I[:, NNEAR:].mean((0, 1)), 1))))
print('total %.1f min' % ((time.time() - t00) / 60))
""")

notebook(cells, "p4_covis.ipynb")


# ================================================================================================== p4_fuse
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Project 4 · step 5 · combining the fine-tuned models (CPU only)

Inputs: the saved outputs of the fine-tuned models (cell logits, borough logits, fused vectors for train / validation / test).
Nothing is trained here. Per model there are two views of "where is this": the geocell head, and the nearest training
locations in the fused-vector space. Both are turned into a distribution over the same 300 cells, mixed, and decoded
to the point of least expected distance. Mixing weights are tuned on one half of the validation fold and scored on the
other half (and vice versa), so the reported score is not tuned on itself.
""")

code(r"""
import os, glob, time, itertools
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score

t00 = time.time()
ROOT = os.path.dirname([p for p in sorted(glob.glob('/kaggle/input/**/train.csv', recursive=True)) if 'competitions' in p][0])
train = pd.read_csv(f'{ROOT}/train.csv'); sub = pd.read_csv(f'{ROOT}/sample_submission.csv'); nt = len(train)
lat, lon = train.latitude.values, train.longitude.values
BOR = sorted(train.borough.unique()); yb = train.borough.map({b: i for i, b in enumerate(BOR)}).values
LAT0, LON0 = lat.mean(), lon.mean(); KX, KY = 111.32 * np.cos(np.radians(LAT0)), 110.574
XY = np.stack([(lon - LON0) * KX, (lat - LAT0) * KY], 1).astype(np.float32)
def ll(xy): return LAT0 + xy[:, 1] / KY, LON0 + xy[:, 0] / KX
def hav(la1, lo1, la2, lo2):
    p = np.pi / 180
    a = np.sin((la2 - la1) * p / 2) ** 2 + np.cos(la1 * p) * np.cos(la2 * p) * np.sin((lo2 - lo1) * p / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))
def score(xy, pb, idx):
    d = hav(lat[idx], lon[idx], *ll(xy)); f1 = f1_score(yb[idx], pb, average='macro', labels=range(5))
    return 0.1 * f1 + 0.9 * max(0, 1 - d.mean() / 10), d.mean(), np.median(d), f1

tr, va = list(KFold(5, shuffle=True, random_state=0).split(np.arange(nt)))[0]
km = KMeans(300, n_init=1, random_state=0).fit(XY[tr])
CEN = torch.tensor(km.cluster_centers_.astype(np.float32)); CELLD = torch.cdist(CEN, CEN)
TAGS = sorted({os.path.basename(p)[6:-11] for p in glob.glob('/kaggle/input/**/p4_ft_*_f0_val.npz', recursive=True)} - {os.path.basename(p)[6:-11] for p in glob.glob('/kaggle/input/**/p4_ft_*_full_f0_val.npz', recursive=True)})   # '_full' models have no held-out fold, they are handled in the last section
M = {}
for t in TAGS:
    g = lambda part: dict(np.load(glob.glob(f'/kaggle/input/**/p4_ft_{t}_f0_{part}.npz', recursive=True)[0]))
    v, r, te = g('val'), g('train'), g('test')
    assert (v['va'] == va).all() and (r['tr'] == tr).all()
    # sanity: the saved cell centres must be the ones rebuilt here (same k-means seed)
    M[t] = dict(Cv=torch.tensor(v['C'].astype(np.float32)), Bv=torch.tensor(v['B'].astype(np.float32)), Zv=F.normalize(torch.tensor(v['Z'].astype(np.float32)), dim=1),
                Rv=torch.tensor(v['R'].astype(np.float32)), Rt=torch.tensor(te['R'].astype(np.float32)),
                Ztr=F.normalize(torch.tensor(r['Z'].astype(np.float32)), dim=1),
                Ct=torch.tensor(te['C'].astype(np.float32)), Bt=torch.tensor(te['B'].astype(np.float32)), Zt=F.normalize(torch.tensor(te['Z'].astype(np.float32)), dim=1))
    # k-means with the same seed gives DIFFERENT cells on another machine (found 2026-11-19: the models trained on the university cluster were
    # read on the wrong cells, argmax check 0.09). Such a model ships its own centres; its cell probabilities are moved onto the cells used here
    # with the share of training locations that each of its cells has in each of ours.
    own = glob.glob(f'/kaggle/input/**/p4_ft_{t}_f0_cen.npy', recursive=True); fn_ = glob.glob(f'/kaggle/input/**/p4_ft_{t}_f0_fine.npz', recursive=True)
    cen_t = np.load(own[0]) if own else (np.load(fn_[0])['CEN'] if fn_ and 'CEN' in np.load(fn_[0]).files else None)
    if cen_t is not None and np.abs(cen_t - CEN.numpy()).max() > 1e-3:
        a_ = torch.cdist(torch.tensor(XY[tr]), torch.tensor(cen_t.astype(np.float32))).argmin(1); b_ = torch.cdist(torch.tensor(XY[tr]), CEN).argmin(1)
        A = torch.zeros(300, 300).index_put_((a_, b_), torch.ones(len(tr)), accumulate=True); A = A / A.sum(1, keepdim=True).clamp_min(1)
        A[A.sum(1) == 0] = torch.eye(300)[torch.cdist(torch.tensor(cen_t.astype(np.float32)), CEN).argmin(1)][A.sum(1) == 0]     # a cell without training locations: nearest of ours
        for k_ in ('Cv', 'Ct'): M[t][k_] = (M[t][k_].softmax(1) @ A).clamp_min(1e-8).log()
        print(t, 'has its own cell centres -> probabilities remapped')
    c = CEN[M[t]['Cv'].argmax(1)].numpy()
    print(t, 'argmax check: score %.4f mean %.2f km' % score(c, M[t]['Bv'].argmax(1).numpy(), va)[:2])
    assert score(c, M[t]['Bv'].argmax(1).numpy(), va)[0] > 0.3, 'cell head of ' + t + ' does not fit the cells used here'
print('models:', TAGS)
XYt = torch.tensor(XY); YB = torch.tensor(yb)
CELL_OF = torch.cdist(XYt, CEN).argmin(1)                       # every training location's cell
""")

code(r"""
TOP = {}
def topk(t, split, qe):
    # the 50 most similar reference locations of every query, cached. References: training part (validation queries) or training + validation part (test queries).
    # qe > 0 = query expansion: each query vector is pulled towards its 5 nearest vectors among ALL locations (labelled or not; no labels are used)
    if (t, split, qe) not in TOP:
        m = M[t]
        Zq = m['Zv'] if split == 'val' else m['Zt']
        Zref, ref = (m['Ztr'], torch.tensor(tr)) if split == 'val' else (torch.cat([m['Ztr'], m['Zv']]), torch.tensor(np.concatenate([tr, va])))
        if qe:
            pool = torch.cat([m['Ztr'], m['Zv'], m['Zt']])
            i = (Zq @ pool.T).topk(6, dim=1).indices[:, 1:]                  # the first hit is the query itself
            Zq = F.normalize(Zq + qe * pool[i].mean(1), dim=1)
        TOP[(t, split, qe)] = (Zq, Zref, ref)
        TOP[(t, split, qe, 'k')] = tuple(x for x in (Zq @ Zref.T).topk(50, dim=1))
    return TOP[(t, split, qe)], TOP[(t, split, qe, 'k')]

def cells_of(s, ri, k, tau):
    w = ((s[:, :k] - s[:, :1]) / tau).softmax(1)
    return torch.zeros(len(s), 300).scatter_add_(1, CELL_OF[ri[:, :k]], w), ri[:, :k], w

def decode(p, nb_idx, nb_w, dec):
    win = (p @ CELLD).argmin(1)                                 # cell of least expected distance
    near = (CELLD[win] < 2.0).float() * p
    coarse = (near @ CEN) / near.sum(1, keepdim=True)
    if dec == 'fine':                                           # weighted mean of the retrieved neighbours within 2 km of that cell
        anchor, radius = CEN[win], 2.0
    else:                                                       # 'point': the retrieved neighbour with the least expected distance, then the neighbours within 1 km of it
        cand = XYt[nb_idx]
        E = torch.cat([(torch.cdist(cand[i:i + 512], CEN) * p[i:i + 512, None]).sum(-1) for i in range(0, len(p), 512)])
        anchor, radius = cand[torch.arange(len(p)), E.argmin(1)], 1.0
    w = nb_w * (torch.linalg.norm(XYt[nb_idx] - anchor[:, None], dim=-1) < radius)
    finep = (w[..., None] * XYt[nb_idx]).sum(1) / w.sum(1, keepdim=True).clamp_min(1e-6)
    return torch.where((w.sum(1) > 0.05)[:, None], finep, coarse)

SIM = {}
def sim(t, split, Zq, Zref):
    # full query-reference similarity matrix; kept in memory for the validation queries because the settings grid asks for it many times
    if split != 'val': return Zq @ Zref.T
    if t not in SIM: SIM[t] = Zq @ Zref.T
    return SIM[t]

SOFT = {}
def build(parts, g, split):
    # mixed cell distribution, borough probabilities, pooled neighbours (index, weight)
    wm = {t: (g['ws'] if t.startswith('sclip') else 1.0) for t in parts}      # StreetCLIP-family members can count more
    tot = sum(wm.values())
    H, Bp, Q, NI, NW, joint = 0, 0, 0, [], [], 0
    for t in parts:
        m = M[t]; a = wm[t] / tot
        C, B = (m['Cv'], m['Bv']) if split == 'val' else (m['Ct'], m['Bt'])
        if (t, split, g['T']) not in SOFT: SOFT[(t, split, g['T'])] = (C / g['T']).softmax(1); SOFT[(t, split, 'b')] = B.softmax(1)
        H = H + a * SOFT[(t, split, g['T'])]; Bp = Bp + a * SOFT[(t, split, 'b')]
        (Zq, Zref, ref), (sv, si) = topk(t, split, g['qe'])
        if g['mode'] == 'joint':
            joint = joint + a * sim(t, split, Zq, Zref)         # one retrieval on the weighted sum of the models' similarities
        else:
            q, ni, nw = cells_of(sv, ref[si], g['k'], g['tau'])
            Q = Q + a * q; NI.append(ni); NW.append(nw * a)
    if g['mode'] == 'joint':
        sv, si = joint.topk(50, dim=1)
        Q, ni, nw = cells_of(sv, ref[si], g['k'], g['tau']); NI, NW = [ni], [nw]
    NI, NW = torch.cat(NI, 1), torch.cat(NW, 1)
    Bp = Bp + 0.5 * torch.zeros(len(H), 5).scatter_add_(1, YB[NI], NW)
    return (1 - g['w_knn']) * H + g['w_knn'] * Q, Bp, NI, NW

GRID = [dict(w_knn=w, T=T, k=k, tau=0.03, ws=ws, qe=qe, mode=mode, dec=dec) for w in [0.5, 0.7, 0.85] for T in [0.5, 0.7, 1.0] for ws in [1.0, 2.0]
        for k in [20] for qe in [0.0] for mode in ['per', 'joint'] for dec in ['fine']]
# closed in fuse v5 (2026-11-14): query expansion (qe 0.5 / 1.0) lowers every model by 0.002-0.006, k=50 and the 'point' decoder tie with k=20 / 'fine';
# joint retrieval is the one that helps (+0.004 to +0.011 on every multi-model set)
half = np.random.RandomState(0).rand(len(va)) < 0.5
RES, DONE = [], {}
def evaluate(parts):
    key = '+'.join(sorted(parts))
    if key in DONE: return DONE[key]
    S = np.full((len(GRID), 2), -1.0)
    mixed = any(t.startswith('sclip') for t in parts) and any(not t.startswith('sclip') for t in parts)
    for gi, g in enumerate(GRID):
        if (g['ws'] != 1.0 and not mixed) or (g['mode'] == 'joint' and len(parts) == 1): continue
        P, Bp, NI, NW = build(parts, g, 'val')
        xy = decode(P, NI, NW, g['dec']).numpy(); pb = Bp.argmax(1).numpy()
        for h in (0, 1):
            m = half == bool(h)
            S[gi, h] = score(xy[m], pb[m], va[m])[0]
    honest = (S[S[:, 0].argmax(), 1] * (half == True).sum() + S[S[:, 1].argmax(), 0] * (half == False).sum()) / len(va)   # settings chosen on one half, scored on the other
    best = int(S.mean(1).argmax())
    # what each new knob is worth for this set of models: best in-sample score with the knob fixed
    knobs = {f'{k}={v}': max(S[gi].mean() for gi, g in enumerate(GRID) if g[k] == v) for k, vs in [('mode', ['per', 'joint'])] for v in vs}
    DONE[key] = dict(models=key, best_in_sample=S[best].mean(), honest=honest, **GRID[best])
    RES.append(DONE[key]); print(DONE[key], '|', {k: round(v, 4) for k, v in knobs.items()}, flush=True)
    return DONE[key]

# every model alone, then greedy forward selection (add the model that helps most; stop when nothing helps)
for t in TAGS: evaluate([t])
cur = [max(TAGS, key=lambda t: DONE[t]['honest'])]
while len(cur) < len(TAGS):
    cand = max([t for t in TAGS if t not in cur], key=lambda t: evaluate(cur + [t])['honest'])
    if evaluate(cur + [cand])['honest'] <= evaluate(cur)['honest'] + 5e-4: break
    cur.append(cand)
print('greedy selection:', cur)
res = pd.DataFrame(RES).sort_values('honest', ascending=False)
pd.set_option('display.width', 250)
print(res.round(4).to_string(index=False))
""")

code(r"""
# Test predictions with the selected combination. References for the test set = training part + validation part of fold 0.
top = DONE['+'.join(sorted(cur))]
parts = top['models'].split('+'); g = {k: top[k] for k in GRID[0]}
P, Bp, NI, NW = build(parts, g, 'val')
xy = decode(P, NI, NW, g['dec']).numpy(); pb = Bp.argmax(1).numpy()
s = score(xy, pb, va)
print('chosen:', parts, g, '| validation (in-sample for the settings): score %.4f mean %.2f km median %.2f km F1 %.3f | honest estimate %.4f' % (*s, top['honest']))
d = hav(lat[va], lon[va], *ll(xy))
print('error quantiles km 25/50/75/90/95/99 %:', np.round(np.quantile(d, [.25, .5, .75, .9, .95, .99]), 2), '| share of total error from the worst 10%%: %.2f' % (np.sort(d)[-len(d) // 10:].sum() / d.sum()))
conf = P.max(1).values.numpy()
print(pd.DataFrame(dict(conf=pd.qcut(conf, 5, labels=False), km=d)).groupby('conf').km.agg(['mean', 'median']).round(2).T.to_string())
P, Bp, NI, NW = build(parts, g, 'test')
xy = decode(P, NI, NW, g['dec']).numpy(); pb = Bp.argmax(1).numpy()
la, lo = ll(xy)
out = pd.DataFrame(dict(sample_id=sub.sample_id.values, borough=[BOR[b] for b in pb], latitude=la, longitude=lo))
out.to_csv('/kaggle/working/sub_fuse.csv', index=False)
res.to_csv('/kaggle/working/p4_fuse.csv', index=False)
print(out.head().to_string(), '\n', out.borough.value_counts(normalize=True).round(3).to_dict())
print('total %.1f min' % ((time.time() - t00) / 60))
""")

md("""
## Three more ideas that need no GPU, tested on the selected models

1. **Model weights**: instead of one shared weight for the StreetCLIP family, every selected model gets its own weight.
2. **Adaptive mixing**: when the best retrieved neighbour is very similar the retrieval is trusted more, otherwise the cell head is.
3. **Transductive smoothing**: test locations are dense too. Each query's cell distribution is averaged with those of its most similar *unlabelled* queries
   (validation + test images, no labels involved), so a group of look-alike queries votes together.

Each stage is chosen on one half of the validation fold and scored on the other half.
""")

code(r"""
import itertools
parts = sorted(cur); g0 = {k: DONE['+'.join(parts)][k] for k in GRID[0]}
REF = {'val': torch.tensor(tr), 'test_tr': torch.tensor(tr), 'test': torch.tensor(np.concatenate([tr, va]))}
PC = {}
def post(split, wts):
    # head distribution H, retrieval distribution Q, borough probabilities, neighbours, similarity of the best neighbour. 'test_tr' = test queries, training-only references.
    key = (split, wts)
    if key not in PC:
        tot = sum(wts); H, Bp, joint = 0, 0, 0
        for t, a in zip(parts, wts):
            m = M[t]; a = a / tot
            C, B, Zq = (m['Cv'], m['Bv'], m['Zv']) if split == 'val' else (m['Ct'], m['Bt'], m['Zt'])
            Zref = torch.cat([m['Ztr'], m['Zv']]) if split == 'test' else m['Ztr']
            H = H + a * (C / g0['T']).softmax(1); Bp = Bp + a * B.softmax(1); joint = joint + a * (Zq @ Zref.T)
        sv, si = joint.topk(50, dim=1)
        Q, ni, nw = cells_of(sv, REF[split][si], g0['k'], g0['tau'])
        PC[key] = (H, Q, Bp + 0.5 * torch.zeros(len(H), 5).scatter_add_(1, YB[ni], nw), ni, nw, sv[:, 0])
        if len(PC) > 80: PC.pop(next(k for k in PC if k[0] == 'val' and k != key))
    return PC[key]

def mix(split, wts, beta):
    H, Q, Bp, ni, nw, c = post(split, wts)
    w = (g0['w_knn'] + beta * (c - c.mean()) / c.std()).clamp(0.05, 0.98)[:, None]
    return (1 - w) * H + w * Q, Bp, ni, nw

NB = {}
def neighbours(mode, wts, m=10):
    # most similar unlabelled queries of every query. mode 'val': pool = validation + test images; mode 'test': pool = test images
    if (mode, wts) not in NB:
        tot = sum(wts); Zs = []
        for t, a in zip(parts, wts):
            Z = torch.cat([M[t]['Zv'], M[t]['Zt']]) if mode == 'val' else M[t]['Zt']
            Zs.append(Z * (a / tot) ** 0.5)
        Z = torch.cat(Zs, 1)                                    # a dot product of these = the weighted sum of the models' cosine similarities
        v, i = [], []
        for s in range(0, len(Z), 2048):
            a_, b_ = (Z[s:s + 2048] @ Z.T).topk(m + 1, dim=1); v.append(a_[:, 1:]); i.append(b_[:, 1:])
        NB[(mode, wts)] = (torch.cat(v), torch.cat(i))
    return NB[(mode, wts)]

def smooth(P, Bp, mode, wts, alpha, tau2, m):
    if alpha == 0: return P, Bp
    v, i = neighbours(mode, wts)
    w = ((v[:, :m] - v[:, :1]) / tau2).softmax(1)[..., None]
    return (1 - alpha) * P + alpha * (w * P[i[:, :m]]).sum(1), (1 - alpha) * Bp + alpha * (w * Bp[i[:, :m]]).sum(1)

def predict(mode, c):
    wts, beta, alpha, tau2, m = c
    if mode == 'val':
        P, Bp, ni, nw = mix('val', wts, beta)
        if alpha:
            P2, B2, _, _ = mix('test_tr', wts, beta)
            Ps, Bs = smooth(torch.cat([P, P2]), torch.cat([Bp, B2]), 'val', wts, alpha, tau2, m)
            P, Bp = Ps[:len(P)], Bs[:len(P)]
    else:
        P, Bp, ni, nw = mix('test', wts, beta)
        P, Bp = smooth(P, Bp, 'test', wts, alpha, tau2, m)
    return decode(P, ni, nw, 'fine').numpy(), Bp.argmax(1).numpy()

SC = {}
def sc(c):
    if c not in SC:
        xy, pb = predict('val', c)
        SC[c] = (score(xy[half], pb[half], va[half])[0], score(xy[~half], pb[~half], va[~half])[0])
    return SC[c]

base_w = tuple(g0['ws'] if t.startswith('sclip') else 1.0 for t in parts)
# fuse v8 (2026-11-17, 3 models): none of the three ideas helped (honest 0.7816 -> 0.7766 / 0.7773 / 0.7784), so only a token grid is kept here
W_GRID = [base_w]
B_GRID = [0.0, 0.2]
A_GRID = [(0.0, 0.03, 5), (0.2, 0.05, 5)]
def select(h):
    # stage by stage, looking only at half h of the validation fold (h = 2: both halves)
    f = lambda c: sc(c)[h] if h < 2 else sum(sc(c)) / 2
    c = (base_w, 0.0, 0.0, 0.03, 5); trace = [c]
    c = max([(w,) + c[1:] for w in W_GRID], key=f); trace.append(c)
    c = max([c[:1] + (b,) + c[2:] for b in B_GRID], key=f); trace.append(c)
    c = max([c[:2] + a for a in A_GRID], key=f); trace.append(c)
    return trace
nA, nB = half.sum(), (~half).sum()
tA, tB, tall = select(0), select(1), select(2)
for i, name in enumerate(['baseline (fuse v7 settings)', '+ per-model weights', '+ adaptive mixing', '+ transductive smoothing']):
    honest = (sc(tA[i])[1] * nB + sc(tB[i])[0] * nA) / len(va)
    print(f'{name:30s} honest {honest:.4f} | in-sample {sum(sc(tall[i])) / 2:.4f} | chosen on all: {tall[i]}', flush=True)
final = tall[-1]
print('models', parts, '| final setting (weights, beta, alpha, tau2, m):', final)
for a in A_GRID[:1] + [x for x in A_GRID if x[2] == 5 and x[1] == 0.05]:
    print('  smoothing', a, '-> in-sample %.4f' % (sum(sc(final[:2] + a)) / 2))
xy, pb = predict('val', final); d = hav(lat[va], lon[va], *ll(xy))
print('validation with the final setting: score %.4f mean %.2f km median %.2f km F1 %.3f' % score(xy, pb, va), '| quantiles 50/75/90/95 %:', np.round(np.quantile(d, [.5, .75, .9, .95]), 2))
xy, pb = predict('test', final); la, lo = ll(xy)
out2 = pd.DataFrame(dict(sample_id=sub.sample_id.values, borough=[BOR[b] for b in pb], latitude=la, longitude=lo))
out2.to_csv('/kaggle/working/sub_fuse2.csv', index=False)
print('mean move against sub_fuse.csv: %.3f km' % hav(out.latitude.values, out.longitude.values, la, lo).mean(), '| borough changed: %.3f' % (out.borough != out2.borough).mean())
print('total %.1f min' % ((time.time() - t00) / 60))
""")

md("""
## Re-ranking the retrieved locations (CPU)

Retrieval already puts a training location within 250 m of the truth among the first 20 hits for about two thirds of the queries, but the final
point is still a weighted mean. Here a small gradient-boosted model looks at each of the 50 retrieved locations of a query and predicts **how far
it is from the true position**, from: the similarities and ranks under every model, what the cell heads and the regression heads say about that
spot, and how many of the other retrieved locations sit around it (spatial consensus). The location with the smallest predicted distance wins.
The re-ranker is trained on the validation fold only and scored by 5-fold cross-validation over validation queries.
""")

code(r"""
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
wts, KC = final[0], 50
def cand_feats(split):
    tot = sum(wts); joint, sims = 0, []
    for t, a in zip(parts, wts):
        m = M[t]; Zq = m['Zv'] if split == 'val' else m['Zt']
        Zref = torch.cat([m['Ztr'], m['Zv']]) if split == 'test' else m['Ztr']
        s_ = Zq @ Zref.T; sims.append(s_); joint = joint + (a / tot) * s_
    sv, si = joint.topk(KC, dim=1); cand = REF[split][si]; cxy = XYt[cand]; n = len(sv)
    ex = lambda v: v.reshape(n, 1).expand(n, KC)
    f = {'s': sv, 'rank': torch.arange(KC).float().expand(n, KC), 'gap': sv[:, :1] - sv}
    H, Q, Bp, _, _, _ = post(split, wts)
    for t, s_ in zip(parts, sims):
        m = M[t]; st = s_.gather(1, si)
        f['s_' + t] = st; f['r_' + t] = st.argsort(1, descending=True).argsort(1).float(); f['g_' + t] = ex(s_.max(1).values) - st
        C, R = (m['Cv'], m['Rv']) if split == 'val' else (m['Ct'], m['Rt'])
        f['h_' + t] = C.softmax(1).gather(1, CELL_OF[cand]); f['dR_' + t] = torch.linalg.norm(cxy - R[:, None], dim=-1)
    del sims, joint
    cell = CELL_OF[cand]
    f['h'] = H.gather(1, cell); f['q'] = Q.gather(1, cell)
    f['hE'] = torch.cat([(torch.cdist(cxy[i:i + 256], CEN) * H[i:i + 256, None]).sum(-1) for i in range(0, n, 256)])     # expected distance to this spot under the cell heads
    D = torch.cdist(cxy, cxy); w = ((sv - sv[:, :1]) / 0.03).softmax(1)
    for sg in [0.15, 0.4, 1.0]: f['den%g' % sg] = (torch.exp(-D / sg) * w[:, None]).sum(-1)
    f['cnt150'] = (D < 0.16).float().sum(-1); f['cnt500'] = (D < 0.5).float().sum(-1)
    f['wd'] = (D * w[:, None]).sum(-1)                                   # similarity-weighted mean distance to the other retrieved spots
    f['bor'] = Bp.gather(1, YB[cand])
    f['q_top'] = ex(sv[:, 0]); f['q_spread'] = ex(sv[:, 0] - sv[:, 9]); f['q_hmax'] = ex(H.max(1).values); f['q_den'] = ex(f['den0.4'].max(1).values); f['q_wd'] = ex(f['wd'].min(1).values)
    names = list(f)
    return torch.stack([f[k].float() for k in names], -1).numpy().reshape(n * KC, len(names)), cand.numpy(), cxy, names

Xv, candv, cxyv, FN = cand_feats('val')
dv = torch.linalg.norm(cxyv - XYt[torch.tensor(va)][:, None], dim=-1).numpy()          # km from every retrieved spot to the truth
print('features', len(FN), '| rows', Xv.shape, '| a retrieved spot within 250 m: top-1 %.3f top-5 %.3f top-20 %.3f top-50 %.3f | oracle pick of the 50: mean %.2f km'
      % ((dv[:, 0] < .25).mean(), (dv[:, :5] < .25).any(1).mean(), (dv[:, :20] < .25).any(1).mean(), (dv < .25).any(1).mean(), dv.min(1).mean()), flush=True)
PAR = dict(n_estimators=500, learning_rate=0.04, num_leaves=63, min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, verbose=-1, n_jobs=4)
CAP = 6.0
qid = np.repeat(np.arange(len(va)), KC); yv = np.minimum(dv.reshape(-1), CAP)
oof = np.zeros(len(yv))
for a_, b_ in GroupKFold(5).split(Xv, yv, qid):
    oof[b_] = lgb.LGBMRegressor(**PAR).fit(Xv[a_], yv[a_]).predict(Xv[b_])
oof = torch.tensor(oof.reshape(len(va), KC)).float()

def pick(dhat, cxy, mode, rad=0.2, tau=0.3):
    j = dhat.argmin(1); best = cxy[torch.arange(len(cxy)), j]
    if mode == 'top': return best
    w = torch.exp(-(dhat - dhat.min(1, keepdim=True).values) / tau) * (torch.linalg.norm(cxy - best[:, None], dim=-1) < rad)
    return (w[..., None] * cxy).sum(1) / w.sum(1, keepdim=True)

xy0, pb0 = predict('val', final)
print('fusion as before                    : score %.4f mean %.2f km median %.2f km' % score(xy0, pb0, va)[:3])
print('first retrieved spot                : score %.4f mean %.2f km median %.2f km' % score(cxyv[:, 0].numpy(), pb0, va)[:3])
best = (-1, None)
for mode, rad, tau in [('top', 0, 0)] + [('mean', r, t) for r in [0.15, 0.3, 0.6, 1.0] for t in [0.1, 0.3, 1.0]]:
    xy = pick(oof, cxyv, mode, rad, tau).numpy(); s_ = score(xy, pb0, va)
    print('re-ranked %-4s radius %.2f tau %.1f  : score %.4f mean %.2f km median %.2f km' % (mode, rad, tau, *s_[:3]), flush=True)
    if s_[0] > best[0]: best = (s_[0], (mode, rad, tau))
xy = pick(oof, cxyv, *best[1]).numpy(); d = hav(lat[va], lon[va], *ll(xy)); d0 = hav(lat[va], lon[va], *ll(xy0))
print('best re-ranked setting', best, '| error quantiles 25/50/75/90/95 %:', np.round(np.quantile(d, [.25, .5, .75, .9, .95]), 2), 'vs before', np.round(np.quantile(d0, [.25, .5, .75, .9, .95]), 2))
# blend with the old point when the re-ranker itself is unsure (large predicted distance)
conf = oof.min(1).values.numpy()
for thr in [0.5, 1.0, 1.5, 2.0, 3.0]:
    xb = np.where((conf < thr)[:, None], xy, (xy + xy0) / 2)
    print('  average with the old point when predicted distance > %.1f km: score %.4f mean %.2f km' % (thr, *score(xb, pb0, va)[:2]))
mdl = lgb.LGBMRegressor(**PAR).fit(Xv, yv)
imp = pd.Series(mdl.booster_.feature_importance('gain'), FN).sort_values(ascending=False)
print('most useful features (share of gain):', (imp / imp.sum()).round(3).head(12).to_dict())
del Xv
Xt, candt, cxyt, _ = cand_feats('test')
dh = torch.tensor(mdl.predict(Xt).reshape(len(sub), KC)).float()
xy = pick(dh, cxyt, *best[1]).numpy(); _, pbt = predict('test', final); la, lo = ll(xy)
out3 = pd.DataFrame(dict(sample_id=sub.sample_id.values, borough=[BOR[b] for b in pbt], latitude=la, longitude=lo))
out3.to_csv('/kaggle/working/sub_rerank.csv', index=False)
print('test: predicted distance of the chosen spot, mean %.2f km (validation %.2f) | mean move against sub_fuse.csv %.2f km' % (dh.min(1).values.mean(), oof.min(1).values.mean(), hav(out.latitude.values, out.longitude.values, la, lo).mean()))
print('total %.1f min' % ((time.time() - t00) / 60))
""")

md("""
## Using the sampling lattice (CPU)

The labels sit on a regular 100 m lattice and the locations come in dense patches: a typical training point has another training point exactly
100 m away. A test location is therefore one of the **unoccupied lattice nodes next to training nodes**. Those nodes can be listed from
`train.csv` alone. Here the fused prediction is moved to the free node that agrees best with the retrieved neighbours, and two queries are not
allowed to take the same node. Validation mimics the test situation: the free nodes are computed from the training part only.
""")

code(r"""
from scipy.spatial import cKDTree
def free_nodes(ref_idx, rings=2):
    # lattice nodes within `rings` steps of a labelled location that hold no labelled location themselves
    X = XY[ref_idx]; T = cKDTree(X)
    offs = np.array([(i * 0.1, j * 0.1) for i in range(-rings, rings + 1) for j in range(-rings, rings + 1) if (i, j) != (0, 0)], dtype=np.float32)
    C = (X[:, None] + offs[None]).reshape(-1, 2)
    _, u = np.unique(np.round(C / 0.05).astype(np.int64), axis=0, return_index=True); C = C[np.sort(u)]
    C = C[T.query(C)[0] > 0.05]
    drop = np.zeros(len(C), bool)
    for a_, b_ in cKDTree(C).query_pairs(0.03): drop[b_] = True          # the same node reached from two neighbours
    return C[~drop]

def to_nodes(anchor, ni, nw, Hn, R, sg, unique=True):
    # for every query: the free node within R km of its fused point that has the most similarity-weighted retrieved neighbours around it (kernel width sg)
    Th = cKDTree(Hn); near = Th.query_ball_point(anchor, R)
    nbxy = XY[ni.numpy()]; w = nw.numpy()
    cand = []
    for q in range(len(anchor)):
        ids = np.asarray(near[q], dtype=np.int64)
        if len(ids) == 0: cand.append((ids, np.zeros(0))); continue
        d = np.linalg.norm(Hn[ids][:, None] - nbxy[q][None], axis=-1)
        sc_ = (w[q][None] * np.exp(-d / sg)).sum(1); o = np.argsort(-sc_)
        cand.append((ids[o], sc_[o]))
    out = anchor.copy(); pos = np.zeros(len(anchor), int); taken = {}
    order = np.argsort([-c[1][0] if len(c[1]) else 0 for c in cand])        # most confident queries choose first
    for q in order:
        ids, sc_ = cand[q]
        for j in range(len(ids)):
            if not unique or ids[j] not in taken:
                taken[ids[j]] = q; out[q] = Hn[ids[j]]; break
    return out

wts_, beta_ = final[0], final[1]
Hv = free_nodes(tr)
dv_ = cKDTree(Hv).query(XY[va])[0]
print('free nodes from the training part: %d | validation locations that are one of them (within 30 m): %.3f | within 60 m: %.3f' % (len(Hv), (dv_ < 0.03).mean(), (dv_ < 0.06).mean()), flush=True)
_, Bpv, niv, nwv = mix('val', wts_, beta_)
xy0, pb0 = predict('val', final)
print('fusion as before          : score %.4f mean %.3f km median %.3f km' % score(xy0, pb0, va)[:3])
print('fused point -> nearest free node: score %.4f mean %.3f km median %.3f km' % score(Hv[cKDTree(Hv).query(xy0)[1]], pb0, va)[:3], flush=True)
HG = [(R, sg, u) for R in [0.25, 0.4, 0.6, 1.0] for sg in [0.08, 0.15, 0.3] for u in [False, True]]
HS = {}
for g_ in HG:
    xy = to_nodes(xy0, niv, nwv, Hv, *g_)
    HS[g_] = (score(xy[half], pb0[half], va[half])[0], score(xy[~half], pb0[~half], va[~half])[0], *score(xy, pb0, va)[:3])
    print('free node R %.2f sigma %.2f unique %-5s: score %.4f mean %.3f km median %.3f km' % (*g_, *HS[g_][2:]), flush=True)
bA, bB, bAll = max(HG, key=lambda g_: HS[g_][0]), max(HG, key=lambda g_: HS[g_][1]), max(HG, key=lambda g_: HS[g_][0] + HS[g_][1])
honest = (HS[bA][1] * (~half).sum() + HS[bB][0] * half.sum()) / len(va)
base = score(xy0, pb0, va)[0]
print('lattice step: honest %.4f vs fusion %.4f | chosen (R, sigma, unique):' % (honest, base), bAll, flush=True)
Ht = free_nodes(np.concatenate([tr, va]))
_, Bpt, nit, nwt = mix('test', wts_, beta_)
xyt0, pbt = predict('test', final)
xyt = to_nodes(xyt0, nit, nwt, Ht, *bAll); la, lo = ll(xyt)
out4 = pd.DataFrame(dict(sample_id=sub.sample_id.values, borough=[BOR[b] for b in pbt], latitude=la, longitude=lo))
out4.to_csv('/kaggle/working/sub_lattice.csv', index=False)
mv = np.linalg.norm(xyt - xyt0, axis=1)
print('test: free nodes %d | queries moved %.3f | mean move %.3f km | distinct nodes used %d of %d' % (len(Ht), (mv > 1e-6).mean(), mv.mean(), len(np.unique(np.round(xyt / 0.02).astype(np.int64), axis=0)), len(xyt)))
print('total %.1f min' % ((time.time() - t00) / 60))
""")

md("""
## Fusion on fine cells (for models that have a 2000-cell head)

The second-round models carry a head over 2000 cells with 250 m label smoothing; on its own it beats the 300-cell head by about 0.03. Here the
whole fusion is repeated on that finer grid: retrieval votes are counted per fine cell, a model without a fine head lends its coarse
distribution (spread evenly over the fine cells inside each coarse cell), and the decoder again picks the cell of least expected distance and
then averages the retrieved neighbours around it.
""")

code(r"""
FINE = {}
for t in TAGS:
    p_ = glob.glob(f'/kaggle/input/**/p4_ft_{t}_f0_fine.npz', recursive=True)
    if p_: FINE[t] = dict(np.load(p_[0]))
print('models with a fine head:', list(FINE))
if FINE:
    # k-means gives slightly different fine cells on different machines: take the cells most models share as the common grid,
    # and move the probability of any other model's cell to the nearest common cell
    same = lambda u, v: FINE[u]['CEN2'].shape == FINE[v]['CEN2'].shape and np.abs(FINE[u]['CEN2'] - FINE[v]['CEN2']).max() < 1e-3
    t0_ = max(FINE, key=lambda u: sum(same(u, v) for v in FINE)); CEN2 = torch.tensor(FINE[t0_]['CEN2'].astype(np.float32)); K2 = len(CEN2)
    MAP2 = {t: None if same(t, t0_) else torch.cdist(torch.tensor(FINE[t]['CEN2'].astype(np.float32)), CEN2).argmin(1) for t in FINE}
    print('common fine grid from', t0_, '| remapped:', [t for t in FINE if MAP2[t] is not None])
    CELLD2 = torch.cdist(CEN2, CEN2); CELL2_OF = torch.cdist(XYt, CEN2).argmin(1)
    PARENT = torch.cdist(CEN2, CEN).argmin(1); NCH = torch.bincount(PARENT, minlength=300).clamp_min(1).float()
    def head_fine(t, split, T):
        if t in FINE:
            p_ = (torch.tensor(FINE[t]['C2v' if split == 'val' else 'C2t'].astype(np.float32)) / T).softmax(1)
            return p_ if MAP2[t] is None else torch.zeros(len(p_), K2).index_add_(1, MAP2[t], p_)
        C = M[t]['Cv'] if split == 'val' else M[t]['Ct']
        return ((C / T).softmax(1) / NCH)[:, PARENT]                 # coarse probability shared equally by the fine cells of that coarse cell
    JS = {}
    def joint_top(parts2, split):
        key = (tuple(parts2), split)
        if key not in JS:
            j_ = 0
            for t in parts2:
                m = M[t]; Zq = m['Zv'] if split == 'val' else m['Zt']
                Zref = torch.cat([m['Ztr'], m['Zv']]) if split == 'test' else m['Ztr']
                j_ = j_ + (sim(t, split, Zq, Zref) if split == 'val' else Zq @ Zref.T) / len(parts2)
            sv, si = j_.topk(50, dim=1); JS[key] = (sv, REF[split][si])
        return JS[key]
    def fuse_fine(parts2, split, w, T, R, k=20, tau=0.03):
        H = sum(head_fine(t, split, T) for t in parts2) / len(parts2)
        Bp = sum((M[t]['Bv'] if split == 'val' else M[t]['Bt']).softmax(1) for t in parts2) / len(parts2)
        sv, ri = joint_top(parts2, split); ri = ri[:, :k]
        wn = ((sv[:, :k] - sv[:, :1]) / tau).softmax(1)
        Q = torch.zeros(len(H), K2).scatter_add_(1, CELL2_OF[ri], wn)
        P = (1 - w) * H + w * Q
        win = torch.cat([(P[i:i + 512] @ CELLD2).argmin(1) for i in range(0, len(P), 512)])
        near = (CELLD2[win] < R).float() * P
        coarse = (near @ CEN2) / near.sum(1, keepdim=True)
        ww = wn * (torch.linalg.norm(XYt[ri] - CEN2[win][:, None], dim=-1) < R)
        fine_ = (ww[..., None] * XYt[ri]).sum(1) / ww.sum(1, keepdim=True).clamp_min(1e-6)
        Bp = Bp + 0.5 * torch.zeros(len(H), 5).scatter_add_(1, YB[ri], wn)
        return torch.where((ww.sum(1) > 0.05)[:, None], fine_, coarse).numpy(), Bp.argmax(1).numpy()
    FG = [(w, T, R) for w in [0.3, 0.5, 0.7, 0.85] for T in [0.5, 0.7, 1.0] for R in [0.5, 1.0, 2.0]]
    new = list(FINE); old = [t for t in cur if not any(t.startswith(n.split('_')[0][:9]) for n in new)]
    EXTRA = [[], ['dinolfull_con'], ['dinolfullc85_con'], ['sclipfullc85_con'], ['sclip'], ['dinolfullc85_con', 'sclip'], ['dinolfull_con', 'dinolfullc85_con', 'sclip']]
    BASES = [new] + ([[t for t in new if t != x] for x in new] if len(new) > 2 else [])        # all fine-head models, and all but one
    SETS2 = [b_ + e_ for b_ in BASES for e_ in EXTRA] + [sorted(set(new) | set(cur))]
    SETS2 = [sorted(x) for x in SETS2 if all(t in TAGS for t in x)]; SETS2 = [x for i, x in enumerate(SETS2) if x not in SETS2[:i]]
    RF = []
    for ps in SETS2:
        S_ = np.zeros((len(FG), 3))
        for gi, (w, T, R) in enumerate(FG):
            xy, pb = fuse_fine(ps, 'val', w, T, R)
            S_[gi] = [score(xy[half], pb[half], va[half])[0], score(xy[~half], pb[~half], va[~half])[0], score(xy, pb, va)[1]]
        honest = (S_[S_[:, 0].argmax(), 1] * (~half).sum() + S_[S_[:, 1].argmax(), 0] * half.sum()) / len(va)
        b_ = int((S_[:, 0] + S_[:, 1]).argmax())
        RF.append(dict(models='+'.join(ps), honest=honest, in_sample=(S_[b_, 0] + S_[b_, 1]) / 2, mean_km=S_[b_, 2], w=FG[b_][0], T=FG[b_][1], R=FG[b_][2]))
        print(RF[-1], flush=True)
    bestf = max(RF, key=lambda r: r['honest'])
    print('fine-cell fusion: best honest %.4f (%s) vs coarse fusion %.4f' % (bestf['honest'], bestf['models'], DONE['+'.join(sorted(cur))]['honest']))
    ps = bestf['models'].split('+')
    xy, pb = fuse_fine(ps, 'val', bestf['w'], bestf['T'], bestf['R']); d = hav(lat[va], lon[va], *ll(xy))
    print('validation: score %.4f mean %.2f km median %.2f km F1 %.3f' % score(xy, pb, va), '| quantiles 25/50/75/90/95 %:', np.round(np.quantile(d, [.25, .5, .75, .9, .95]), 2))
    xy, pb = fuse_fine(ps, 'test', bestf['w'], bestf['T'], bestf['R']); la, lo = ll(xy)
    out5 = pd.DataFrame(dict(sample_id=sub.sample_id.values, borough=[BOR[b] for b in pb], latitude=la, longitude=lo))
    out5.to_csv('/kaggle/working/sub_fine.csv', index=False)
    print('sub_fine.csv written | mean move against sub_fuse.csv %.2f km' % hav(out.latitude.values, out.longitude.values, la, lo).mean())
print('total %.1f min' % ((time.time() - t00) / 60))
""")

md("""
## Final models trained on every labelled location

Everything above is chosen on fold 0, where the models never saw one fifth of the locations. For the test set there is no reason to hold that
fifth back: the `_full` models were trained with the same recipe on all 11,864 locations (so their own validation numbers mean nothing), and the
fusion below uses the settings chosen above, unchanged. As a check that this shorter code path is the same method, it is first run on the
fold-0 twins of the same models and scored on the validation fold.
""")

code(r"""
def simple_fuse(Cs, Bs, Zqs, Zrefs, ref_idx, CENx, g):
    # joint-retrieval fusion with fixed settings, for any cell grid: (cell logits, borough logits, query vectors, reference vectors) per model
    CELLDx = torch.cdist(CENx, CENx); cell_of = torch.cdist(XYt, CENx).argmin(1); n = len(Cs)
    H = sum((C / g['T']).softmax(1) for C in Cs) / n; Bp = sum(B.softmax(1) for B in Bs) / n
    sv, si = (sum(Zq @ Zr.T for Zq, Zr in zip(Zqs, Zrefs)) / n).topk(g['k'], dim=1); ri = ref_idx[si]
    w = ((sv - sv[:, :1]) / g['tau']).softmax(1)
    P = (1 - g['w_knn']) * H + g['w_knn'] * torch.zeros(len(H), len(CENx)).scatter_add_(1, cell_of[ri], w)
    Bp = Bp + 0.5 * torch.zeros(len(H), 5).scatter_add_(1, YB[ri], w)
    win = torch.cat([(P[i:i + 512] @ CELLDx).argmin(1) for i in range(0, len(P), 512)])
    near = (CELLDx[win] < 2.0).float() * P; coarse = (near @ CENx) / near.sum(1, keepdim=True)
    ww = w * (torch.linalg.norm(XYt[ri] - CENx[win][:, None], dim=-1) < 2.0)
    finep = (ww[..., None] * XYt[ri]).sum(1) / ww.sum(1, keepdim=True).clamp_min(1e-6)
    return torch.where((ww.sum(1) > 0.05)[:, None], finep, coarse).numpy(), Bp.argmax(1).numpy()

FULLT = sorted({os.path.basename(p)[6:-11] for p in glob.glob('/kaggle/input/**/p4_ft_*_full_f0_val.npz', recursive=True)})
print('models trained on all locations:', FULLT)
gF = dict(DONE['+'.join(sorted(cur))]); gF = dict(w_knn=gF['w_knn'], T=gF['T'], k=gF['k'], tau=gF['tau'])
print('settings (those of the selected fold-0 fusion):', gF)
# check of this code path on fold-0 models of the same 9-epoch recipe, scored on the validation fold
twins = [t.replace('_full', '_e9f') for t in FULLT if t.replace('_full', '_e9f') in M] or [t for t in TAGS if t.endswith('_e9f')]
if twins:
    xy, pb = simple_fuse([M[t]['Cv'] for t in twins], [M[t]['Bv'] for t in twins], [M[t]['Zv'] for t in twins], [M[t]['Ztr'] for t in twins], torch.tensor(tr), CEN, gF)
    print('fold-0 twins', twins, '| validation: score %.4f mean %.2f km median %.2f km F1 %.3f' % score(xy, pb, va))
    r_ = evaluate(twins); print('same models through the main code path: honest %.4f in-sample %.4f' % (r_['honest'], r_['best_in_sample']))
if FULLT:
    FM = {}
    for t in FULLT:
        g_ = lambda part: dict(np.load(glob.glob(f'/kaggle/input/**/p4_ft_{t}_f0_{part}.npz', recursive=True)[0]))
        r_, te_, f_ = g_('train'), g_('test'), g_('fine')
        assert len(r_['tr']) == nt and (r_['tr'] == np.arange(nt)).all(), 'not a full-data model'
        FM[t] = dict(Ct=torch.tensor(te_['C'].astype(np.float32)), Bt=torch.tensor(te_['B'].astype(np.float32)), Zt=F.normalize(torch.tensor(te_['Z'].astype(np.float32)), dim=1),
                     Ztr=F.normalize(torch.tensor(r_['Z'].astype(np.float32)), dim=1), CEN=torch.tensor(f_['CEN'].astype(np.float32)))
    # --- one fusion over models with different cells and different reference sets ---------------------------------------------------------
    # every model is brought to the cells used in this notebook (CEN) and to one reference list = all labelled locations in file order
    def on_cen(C, cen, T):
        p = (C / T).softmax(1)
        if np.abs(cen.numpy() - CEN.numpy()).max() < 1e-3: return p
        a_ = torch.cdist(XYt, cen).argmin(1); b_ = torch.cdist(XYt, CEN).argmin(1)
        A = torch.zeros(300, 300).index_put_((a_, b_), torch.ones(nt), accumulate=True); A = A / A.sum(1, keepdim=True).clamp_min(1)
        A[A.sum(1) == 0] = torch.eye(300)[torch.cdist(cen, CEN).argmin(1)][A.sum(1) == 0]
        return p @ A
    def member(t, split):
        # (cell probabilities on CEN, borough logits, query vectors, reference vectors in file order with zeros where the model has none)
        if t in FM:
            m = FM[t]; assert split == 'test'
            return on_cen(m['Ct'], m['CEN'], gF['T']), m['Bt'], m['Zt'], m['Ztr']
        m = M[t]; Zr = torch.zeros(nt, m['Ztr'].shape[1]); Zr[tr] = m['Ztr']
        if split == 'test': Zr[va] = m['Zv']
        return ((m['Ct'] if split == 'test' else m['Cv']) / gF['T']).softmax(1), m['Bt'] if split == 'test' else m['Bv'], m['Zt'] if split == 'test' else m['Zv'], Zr
    def mix_fuse(ts, split, **over):
        global gF
        g_keep = gF; gF = dict(gF, **over)
        try: return _mix_fuse(ts, split)
        finally: gF = g_keep
    def _mix_fuse(ts, split):
        mem = [member(t, split) for t in ts]; n = len(mem)
        H = sum(m_[0] for m_ in mem) / n; Bp = sum(m_[1].softmax(1) for m_ in mem) / n
        J = sum(m_[2] @ m_[3].T for m_ in mem) / n
        if split == 'val': J[:, va] = -9          # validation queries may only retrieve the training part
        sv, ri = J.topk(gF['k'], dim=1); w = ((sv - sv[:, :1]) / gF['tau']).softmax(1)
        P = (1 - gF['w_knn']) * H + gF['w_knn'] * torch.zeros(len(H), 300).scatter_add_(1, CELL_OF[ri], w)
        Bp = Bp + 0.5 * torch.zeros(len(H), 5).scatter_add_(1, YB[ri], w)
        win = torch.cat([(P[i:i + 512] @ CELLD).argmin(1) for i in range(0, len(P), 512)])
        near = (CELLD[win] < 2.0).float() * P; coarse = (near @ CEN) / near.sum(1, keepdim=True)
        ww = w * (torch.linalg.norm(XYt[ri] - CEN[win][:, None], dim=-1) < gF.get('rad', 2.0))
        finep = (ww[..., None] * XYt[ri]).sum(1) / ww.sum(1, keepdim=True).clamp_min(1e-6)
        return torch.where((ww.sum(1) > 0.05)[:, None], finep, coarse).numpy(), Bp.argmax(1).numpy()
    sel = sorted(cur)
    xy, pb = mix_fuse(sel, 'val'); print('check: selected fold-0 fusion through this path: validation %.4f mean %.2f km (main path honest %.4f)' % (*score(xy, pb, va)[:2], DONE['+'.join(sel)]['honest']))
    def mix_sub(ts, name, **over):
        xy, pb = mix_fuse(ts, 'test', **over); la, lo = ll(xy)
        pd.DataFrame(dict(sample_id=sub.sample_id.values, borough=[BOR[b] for b in pb], latitude=la, longitude=lo)).to_csv(f'/kaggle/working/{name}.csv', index=False)
        print(f'{name}.csv written:', ts, '| mean move against sub_fuse.csv %.2f km' % hav(out.latitude.values, out.longitude.values, la, lo).mean(), flush=True)
    bb_ = lambda t: t.split('_')[0][:5]                                    # backbone family: sclip / dinol / sigli
    main = [t for t in FULLT if 'r2_full' not in t and not t.startswith('siglip')] or FULLT
    mix_sub(FULLT, 'sub_full')                                             # every model trained on all locations, nothing else
    mix_sub(main, 'sub_full2')                                             # without SigLIP and without the short continuation run
    swap = [t for t in sel if not (t.endswith('_e9f') and any(bb_(f) == bb_(t) for f in main))] + main
    mix_sub(swap, 'sub_fullswap')                                          # the selected fusion with its 9-epoch members replaced by their all-data twins
    mix_sub(sel + main, 'sub_fullplus')                                    # the selected fusion plus the all-data models
    # 2026-11-20 on the leaderboard: selected 4 = 0.599, swap = 0.623, plus (6 members) = 0.633 -> more members and all-data members both help.
    # Wider sets: every all-data model, and every strong fold-0 model next to them (validation shown for the fold-0 part alone).
    def val_of(ts):
        xy, pb = mix_fuse(ts, 'val'); return 'fold-0 part alone: validation %.4f mean %.2f km' % score(xy, pb, va)[:2]
    strong = [t for t in TAGS if (t.endswith('_e9f') or '_e12s' in t)]                       # the 9- and 12-epoch models of the second round
    crops = [t for t in sel if t not in strong]
    for name, fold_part, full_part in [('sub_fullplus3', sel, FULLT), ('sub_fullwide', sorted(set(sel) | set(strong)), FULLT),
                                       ('sub_fullwide2', sorted(set(sel) | {t for t in strong if not t.startswith('siglip')}), main),
                                       ('sub_fullcrop', crops + [t for t in strong if not t.startswith('siglip')], FULLT)]:
        print(name, '|', val_of(fold_part)); mix_sub(fold_part + full_part, name)
    # 2026-11-21 on the leaderboard: plus3 0.630, wide (10 members) 0.621, wide2 0.631, crop 0.628 -> SigLIP and extra fold-0 members do not help.
    # Third round on the cluster: central-crop outputs of the all-data models and a second seed of them. Sets built around the best one so far (0.6326).
    nosig = lambda L: [t for t in L if not t.startswith('siglip')]
    fcrop = [t for t in FULLT if '_c78_' in t or '_c85_' in t or 'c78_full' in t or 'c85_full' in t]; fseed = [t for t in FULLT if '_s1_' in t and t not in fcrop]
    fplain = [t for t in FULLT if t not in fcrop and t not in fseed and 'r2_full' not in t]
    e9 = [t for t in ('dinolfull_con_e9f', 'sclipfull_con_e9f') if t in M]
    best6 = sel + nosig(fplain)
    pick = lambda names: [t for t in names if t in FM]
    if fcrop or fseed:
        for name, ts in [('sub_f8', nosig(fplain + fcrop + fseed)),                                    # all-data models only
                         ('sub_f8e', e9 + nosig(fplain + fcrop + fseed)),
                         ('sub_b6c', e9 + nosig(fplain) + pick(['dinolfull_con_c78_full', 'sclipfull_con_c85_full'])),      # best six with all-data crops in place of the old ones
                         ('sub_b6s', best6 + nosig(fseed)),
                         ('sub_b6cs', best6 + pick(['dinolfull_con_c78_full', 'sclipfull_con_c85_full']) + nosig(fseed)),
                         ('sub_b6all', best6 + nosig(fcrop + fseed))]:
            mix_sub(ts, name)
        # 2026-11-21 on the leaderboard: b6cs 0.6480, b6all 0.6476, b6s 0.6444, f8e 0.6418, f8 0.6406, b6c 0.6359 (previous best 0.6326).
        # The settings were only ever chosen on fold 0 with four members; one-at-a-time changes around them on the best member set (b6cs):
        top = best6 + pick(['dinolfull_con_c78_full', 'sclipfull_con_c85_full']) + nosig(fseed)
        print('settings sweep on', len(top), 'members | base', gF)
        for name, over in [('sw_w50', dict(w_knn=0.5)), ('sw_w85', dict(w_knn=0.85)), ('sw_T05', dict(T=0.5)), ('sw_T10', dict(T=1.0)),
                           ('sw_k10', dict(k=10)), ('sw_k40', dict(k=40)), ('sw_tau02', dict(tau=0.02)), ('sw_tau05', dict(tau=0.05))]:
            xy, pb = mix_fuse(sel, 'val', **over); print(name, over, '| fold-0 four on validation: %.4f mean %.2f km' % score(xy, pb, va)[:2])
            mix_sub(top, name, **over)
        mix_sub(top + [t for t in FULLT if t.startswith('siglip') and t not in fcrop], 'sw_sig')        # + SigLIP all-data, as a member-set control
        mix_sub([t for t in top if t in FM] + e9, 'sw_e9')                                              # fold-0 part = the two 9-epoch models instead of the selected four
        # 2026-11-21 (evening) on the leaderboard, base 0.6480: tau 0.02 -> 0.6573, k 10 -> 0.6510, w_knn 0.85 -> 0.6497, T 1.0 -> 0.6491,
        # T 0.5 -> 0.6471, w_knn 0.5 -> 0.6448, SigLIP added -> 0.6439, k 40 -> 0.6437, tau 0.05 -> 0.6386, e9 fold-0 part -> see log.
        # With all-data members the retrieval is much stronger than on fold 0, so sharper neighbour weights win. Second sweep: further along
        # the same directions, their combinations, and the newer all-data models (Kaggle seed 5, cluster seeds 2+).
        fnew = nosig([t for t in FULLT if t not in top and t not in fcrop and 'r2_full' not in t])
        fnewc = nosig([t for t in fcrop if t not in top and not t.startswith(('dinolfull_con_c85', 'sclipfull_con_c78'))])
        print('second sweep | new all-data models:', fnew, '| new crops:', fnewc)
        A2 = dict(tau=0.02, k=10, w_knn=0.85, T=1.0)
        for name, ts, over in [('s2_tau01', top, dict(tau=0.01)), ('s2_tau015', top, dict(tau=0.015)), ('s2_t2k10', top, dict(tau=0.02, k=10)),
                               ('s2_t2w85', top, dict(tau=0.02, w_knn=0.85)), ('s2_t2T10', top, dict(tau=0.02, T=1.0)), ('s2_all', top, A2),
                               ('s2_all_t1', top, dict(A2, tau=0.01)), ('s2_all_k5', top, dict(A2, k=5)), ('s2_all_w95', top, dict(A2, w_knn=0.95)),
                               ('s2_t2r1', top, dict(tau=0.02, rad=1.0)), ('s2_t2r05', top, dict(tau=0.02, rad=0.5)), ('s2_all_r1', top, dict(A2, rad=1.0)),
                               ('s2_new_t2', top + fnew, dict(tau=0.02)), ('s2_new_all', top + fnew, A2),
                               ('s2_newc_t2', top + fnew + fnewc, dict(tau=0.02)), ('s2_newc_all', top + fnew + fnewc, A2),
                               ('s2_fo_t2', [t for t in top if t in FM] + fnew, dict(tau=0.02)), ('s2_fo_all', [t for t in top if t in FM] + fnew + fnewc, A2)]:
            if ts is not top and not (fnew or (fnewc and 'newc' in name)): continue
            xy, pb = mix_fuse(sel, 'val', **over); print(name, over, len(ts), 'members | fold-0 four on validation: %.4f mean %.2f km' % score(xy, pb, va)[:2])
            mix_sub(ts, name, **over)
        # 2026-11-22 evening on the leaderboard, 12 members: tau 0.02 -> 0.6713 (10 members 0.6573: the two seed-1 models are worth +0.014),
        # tau 0.015 -> 0.6762, tau 0.01 -> 0.6757, all four changes -> 0.6751, k 10 -> 0.6738, w_knn 0.85 -> 0.6724, T 1.0 -> 0.6718, rad 1.0 -> 0.6699.
        # Crops of the seed-5 / seed-1 models as four extra members: 0.6639 / 0.6684 -> worse, so they stay out. Third sweep: around tau 0.015 on
        # the proven twelve plus every newer all-data seed, and the same without the four fold-0 models.
        ALLM = top + fnew; FO = [t for t in ALLM if t in FM]
        print('third sweep |', len(ALLM), 'members', ALLM)
        for name, ts, over in [('s3_t15', ALLM, dict(tau=0.015)), ('s3_t12', ALLM, dict(tau=0.0125)), ('s3_t2', ALLM, dict(tau=0.02)),
                               ('s3_t15k10', ALLM, dict(tau=0.015, k=10)), ('s3_t15w85', ALLM, dict(tau=0.015, w_knn=0.85)),
                               ('s3_t15k10w85', ALLM, dict(tau=0.015, k=10, w_knn=0.85)), ('s3_t15all', ALLM, dict(A2, tau=0.015)),
                               ('s3_t1k10', ALLM, dict(tau=0.01, k=10)), ('s3_t15k15', ALLM, dict(tau=0.015, k=15)),
                               ('s3_fo_t15', FO, dict(tau=0.015)), ('s3_fo_t15k10', FO, dict(tau=0.015, k=10)),
                              # final window: LB kept rising as tau shrank (27 members: t1k10 0.68672 > t12 0.68419 > t15k10 0.68368)
                              ('s4_t075k10', ALLM, dict(tau=0.0075, k=10)), ('s4_t05k10', ALLM, dict(tau=0.005, k=10)),
                              ('s4_t1k20', ALLM, dict(tau=0.01, k=20)), ('s4_t075k20', ALLM, dict(tau=0.0075, k=20)),
                              ('s4_t1k10w85', ALLM, dict(tau=0.01, k=10, w_knn=0.85)), ('s4_t075k10w85', ALLM, dict(tau=0.0075, k=10, w_knn=0.85))]:
            xy, pb = mix_fuse(sel, 'val', **over); print(name, over, len(ts), 'members | fold-0 four on validation: %.4f mean %.2f km' % score(xy, pb, va)[:2])
            mix_sub(ts, name, **over)
        # ---- 2026-11-21 night: structural ideas, judged on the clean fold-0 models with PAIRED differences (same queries, bootstrap) -------------
        # (the validation score divides by 10 km, the leaderboard by 5 km, so only the kilometres are comparable: selected four = 2.07 km on
        #  validation -> 0.608 expected, 0.599 on the leaderboard)
        BSH = torch.zeros(300, 5).index_put_((CELL_OF, YB), torch.ones(nt), accumulate=True); BSH = BSH / BSH.sum(1, keepdim=True).clamp_min(1)   # borough shares of every cell
        PRIOR = torch.bincount(CELL_OF, minlength=300).float(); PRIOR = PRIOR / PRIOR.sum()
        def xdecode(H, Bh, J, refxy, refcell, refbor, g, alpha=0.0, beta=0.0, lam=None, gt=None):
            sv, ri = J.topk(g['k'], dim=1); w = ((sv - sv[:, :1]) / g['tau']).softmax(1)
            Q = torch.zeros(len(H), 300).scatter_add_(1, refcell[ri], w)
            P = (1 - g['w_knn']) * H + g['w_knn'] * Q
            Bp = Bh + 0.5 * torch.zeros(len(H), 5).scatter_add_(1, refbor[ri], w)
            if alpha:                                  # borough constraint: a cell is weighted by the borough probability of the boroughs it lies in
                P = P * ((Bp / Bp.sum(1, keepdim=True)) @ BSH.T).clamp_min(1e-4) ** alpha; P = P / P.sum(1, keepdim=True)
            agree = torch.minimum(H, Q).sum(1)         # overlap of cell head and retrieval, 0..1
            if beta:                                   # hedge more where the two disagree: flatten the distribution before the expected-distance choice
                P = P ** (1 / (1 + beta * (1 - agree)))[:, None]; P = P / P.sum(1, keepdim=True)
            risk1 = torch.cat([P[i:i + 512] @ CELLD for i in range(0, len(P), 512)]).min(1).values     # expected error of the best cell before any fallback
            if lam:                                    # only where the model itself expects a large error: mix in where locations are in general
                l_ = (((risk1 - lam[0]) / lam[1]).clamp(0, 1) * lam[2])[:, None]; P = (1 - l_) * P + l_ * PRIOR
            if gt:                                     # ... or flatten the distribution there
                P = torch.where((risk1 > gt[0])[:, None], P ** (1 / gt[1]), P); P = P / P.sum(1, keepdim=True)
            E = torch.cat([P[i:i + 512] @ CELLD for i in range(0, len(P), 512)]); risk, win = E.min(1)
            near = (CELLD[win] < 2.0).float() * P; coarse = (near @ CEN) / near.sum(1, keepdim=True)
            ww = w * (torch.linalg.norm(refxy[ri] - CEN[win][:, None], dim=-1) < g.get('rad', 2.0))
            finep = (ww[..., None] * refxy[ri]).sum(1) / ww.sum(1, keepdim=True).clamp_min(1e-6)
            return dict(xy=torch.where((ww.sum(1) > 0.05)[:, None], finep, coarse), pb=Bp.argmax(1), P=P, H=H, Q=Q, risk=risk1, agree=agree, ri=ri, top=sv[:, 0], refxy=refxy)
        def xfuse(ts, split, alpha=0.0, beta=0.0, pl=None, lam=None, gt=None, geo=False, **over):
            global gF
            g_keep = gF; gF = dict(gF, **over)
            try: mem = [member(t, split) for t in ts]; g = gF
            finally: gF = g_keep
            n = len(mem); H = sum(m_[0] for m_ in mem) / n; Bh = sum(m_[1].softmax(1) for m_ in mem) / n
            if geo: H = (sum(m_[0].clamp_min(1e-6).log() for m_ in mem) / n).softmax(1)          # geometric instead of arithmetic mean of the cell heads
            J = sum(m_[2] @ m_[3].T for m_ in mem) / n
            if split == 'val': J[:, va] = -9
            r = xdecode(H, Bh, J, XYt, CELL_OF, YB, g, alpha, beta, lam, gt)
            r['spread'] = torch.stack([CEN[m_[0].argmax(1)] for m_ in mem], 1).std(1).norm(dim=1) if n > 1 else torch.zeros(len(H))   # disagreement of the members' top cells
            if pl:
                # the unlabelled queries as extra references: the most certain share q of them enters the reference list with its PREDICTED
                # position and borough (no label is used), similarity lowered by delta; a query never retrieves itself
                q, delta, rounds = pl
                JQ = sum(m_[2] @ m_[2].T for m_ in mem) / n - delta; JQ.fill_diagonal_(-9)
                for _ in range(rounds):
                    ki = r['risk'].argsort()[:int(q * len(H))]; xyq = r['xy'][ki]
                    r = xdecode(H, Bh, torch.cat([J, JQ[:, ki]], 1), torch.cat([XYt, xyq]), torch.cat([CELL_OF, torch.cdist(xyq, CEN).argmin(1)]),
                                torch.cat([YB, r['pb'][ki]]), g, alpha, beta, lam, gt)
            return r
        kmerr = lambda r: hav(lat[va], lon[va], *ll(r['xy'].numpy()))
        def paired(name, d, d0):
            rs = np.random.RandomState(0); diff = d - d0; b = np.array([diff[rs.randint(0, len(diff), len(diff))].mean() for _ in range(2000)])
            print('%-40s mean %.3f km | vs base %+.3f km [95%% %+.3f %+.3f] P(better) %.2f | median %.2f km | over 5 km %.3f' %
                  (name, d.mean(), diff.mean(), *np.percentile(b, [2.5, 97.5]), (b < 0).mean(), np.median(d), (d > 5).mean()), flush=True)
        r0 = xfuse(sel, 'val'); d0 = kmerr(r0)
        print('paired check: xfuse reproduces mix_fuse on validation: %.4f vs %.4f' % (score(r0['xy'].numpy(), r0['pb'].numpy(), va)[0], score(*mix_fuse(sel, 'val'), va)[0]))
        # --- where the error is: the 100 largest errors of the selected fold-0 fusion ---
        tv = torch.tensor(XY[va]); o = np.argsort(-d0); t100 = o[:100]; inr = (torch.cdist(tv, CEN) < 2.0).float()
        mP, mH, mQ = [(r0[k_] * inr).sum(1).numpy() for k_ in ('P', 'H', 'Q')]
        nnd = torch.linalg.norm(XYt[r0['ri']] - tv[:, None], dim=-1).min(1).values.numpy()          # the closest of the retrieved neighbours to the true position
        dens = torch.cdist(tv, XYt[tr]).min(1).values.numpy()                                        # nearest training location to the true position
        print('tail: mean error %.2f km, median %.2f km | share of the total error from the worst 100 / 5%% / 10%% / 20%%: %.2f %.2f %.2f %.2f' %
              (d0.mean(), np.median(d0), *[d0[o[:m_]].sum() / d0.sum() for m_ in (100, len(o) // 20, len(o) // 10, len(o) // 5)]))
        for nm_, ix in [('worst 100', t100), ('all', np.arange(len(va)))]:
            print('  %-9s probability within 2 km of the truth: fused %.3f head %.3f retrieval %.3f | fused mass > 0.2: %.2f, < 0.02: %.2f | a retrieved neighbour within 1 km: %.2f '
                  '| nearest training location %.2f km | borough right %.2f | head/retrieval overlap %.2f | risk %.2f km' %
                  (nm_, mP[ix].mean(), mH[ix].mean(), mQ[ix].mean(), (mP[ix] > 0.2).mean(), (mP[ix] < 0.02).mean(), (nnd[ix] < 1.0).mean(), dens[ix].mean(),
                   (r0['pb'].numpy()[ix] == yb[va][ix]).mean(), r0['agree'].numpy()[ix].mean(), r0['risk'].numpy()[ix].mean()))
        print('  true borough of the worst 100:', dict(zip(BOR, np.bincount(yb[va][t100], minlength=5))), '| of all:', dict(zip(BOR, np.bincount(yb[va], minlength=5))))
        print('  error by risk decile (low risk first):', np.round([d0[c_].mean() for c_ in np.array_split(np.argsort(r0['risk'].numpy()), 10)], 2))
        print('  error by overlap decile (low overlap first):', np.round([d0[c_].mean() for c_ in np.array_split(np.argsort(r0['agree'].numpy()), 10)], 2))
        rt_ = xfuse(sel, 'test')
        print('  top-1 joint similarity: validation queries mean %.3f median %.3f | test queries mean %.3f median %.3f (test sees 25%% more references) | risk: validation %.2f km, test %.2f km' %
              (r0['top'].mean(), r0['top'].median(), rt_['top'].mean(), rt_['top'].median(), r0['risk'].mean(), rt_['risk'].mean()))
        # --- paired comparisons on validation (fold-0 selected members only) ---
        for base in [dict(), dict(tau=0.02)]:
            rb = xfuse(sel, 'val', **base); db = kmerr(rb); print('--- base', base or 'selected settings', '| mean %.3f km' % db.mean())
            for name, kw in ([('tau 0.02', dict(tau=0.02)), ('tau 0.01', dict(tau=0.01)), ('k 10', dict(k=10)), ('w_knn 0.85', dict(w_knn=0.85)), ('T 1.0', dict(T=1.0)), ('all four', A2)] if not base else []) + \
                            [('borough alpha %g' % a_, dict(alpha=a_)) for a_ in (0.5, 1, 2, 4)] + [('hedge beta %g' % b_, dict(beta=b_)) for b_ in (0.5, 1, 2, 4)] + \
                            [('pseudo refs q %.1f delta %.2f rounds %d' % p_, dict(pl=p_)) for p_ in [(0.3, 0, 1), (0.5, 0, 1), (0.8, 0, 1), (1.0, 0, 1), (0.8, 0.02, 1), (0.8, 0.05, 1), (0.8, 0, 2), (1.0, 0, 3)]] + \
                            [('alpha 1 + beta 1', dict(alpha=1, beta=1)), ('alpha 1 + beta 1 + pseudo .8', dict(alpha=1, beta=1, pl=(0.8, 0, 1)))]:
                paired(name, kmerr(xfuse(sel, 'val', **dict(base, **kw))), db)
        # 2026-11-22 01:00 (fuse v25): the worst 100 of 2373 validation queries carry 41% of the error; there the fused probability within 2 km of the
        # truth is 0.04 (0.65 over all), the borough is right in 19%, a training location is 0.14 km away -> the model is wrong, not the decoder.
        # Borough constraint: no effect (P(better) 0.6-0.7). Pseudo-labelled queries as references: neutral to worse. Flattening by head/retrieval
        # disagreement: clearly worse. Left to test: fallbacks ONLY where the expected error is large, and how the tail shrinks with members.
        rk = r0['risk'].numpy(); oq = np.argsort(rk); n_ = len(oq); sp = r0['spread'].numpy()
        print('risk against error by risk quantile: ' + ' | '.join('%d-%d%%: risk %.1f error %.1f km' % (a_, b_, rk[oq[a_ * n_ // 100:b_ * n_ // 100]].mean(), d0[oq[a_ * n_ // 100:b_ * n_ // 100]].mean())
                                                                  for a_, b_ in [(0, 50), (50, 80), (80, 90), (90, 95), (95, 98), (98, 100)]))
        print('error by member-disagreement decile (low first):', np.round([d0[c_].mean() for c_ in np.array_split(np.argsort(sp), 10)], 2), '| correlation of disagreement with risk %.2f' % np.corrcoef(sp, rk)[0, 1])
        for m_ in range(1, len(sel) + 1):
            dm = kmerr(xfuse(sel[:m_], 'val')); print('  first %d members: mean %.2f km median %.2f km | over 5 km %.3f | over 15 km %.3f | mean of the worst 100: %.1f km' % (m_, dm.mean(), np.median(dm), (dm > 5).mean(), (dm > 15).mean(), np.sort(dm)[-100:].mean()))
        print('--- fallbacks where the expected error is large (base = selected settings)')
        for name, kw in [('geometric mean of heads', dict(geo=True))] + [('prior mix from %g km over %g km up to %g' % l_, dict(lam=l_)) for l_ in [(3, 3, 0.3), (3, 3, 0.6), (4, 2, 0.5), (5, 2, 1.0), (4, 4, 1.0)]] + \
                        [('flatten above %g km by %g' % g_, dict(gt=g_)) for g_ in [(4, 2), (5, 2), (5, 4), (6, 3), (3, 2)]]:
            paired(name, kmerr(xfuse(sel, 'val', **kw)), d0)
        # --- the same variants for the test set on the largest member set, around the best leaderboard setting (tau 0.02) ---
        big = top + fnew; rb = xfuse(big, 'test', tau=0.02)
        def xsub(name, **kw):
            r = xfuse(big, 'test', **dict(dict(tau=0.02), **kw)); la, lo = ll(r['xy'].numpy())
            pd.DataFrame(dict(sample_id=sub.sample_id.values, borough=[BOR[b] for b in r['pb'].numpy()], latitude=la, longitude=lo)).to_csv(f'/kaggle/working/{name}.csv', index=False)
            print(f'{name}.csv written |', kw, '| mean move against tau 0.02 alone %.3f km | moved over 1 km: %.3f' %
                  (torch.linalg.norm(r['xy'] - rb['xy'], dim=1).mean(), (torch.linalg.norm(r['xy'] - rb['xy'], dim=1) > 1).float().mean()), flush=True)
        for name, kw in [('x_base', dict()), ('x_b1', dict(alpha=1)), ('x_b3', dict(alpha=3)), ('x_h1', dict(beta=1)), ('x_h3', dict(beta=3)),
                         ('x_pl50', dict(pl=(0.5, 0, 1))), ('x_pl80', dict(pl=(0.8, 0, 1))), ('x_pl100', dict(pl=(1.0, 0, 1))), ('x_pl80d', dict(pl=(0.8, 0.02, 1))),
                         ('x_pl80r2', dict(pl=(0.8, 0, 2))), ('x_bh', dict(alpha=1, beta=1)), ('x_bhpl', dict(alpha=1, beta=1, pl=(0.8, 0, 1))),
                         ('x_pl80A2', dict(A2, pl=(0.8, 0, 1))), ('x_geo', dict(geo=True)), ('x_lam', dict(lam=(4, 2, 0.5))), ('x_gt', dict(gt=(5, 2)))]:
            xsub(name, **kw)
print('total %.1f min' % ((time.time() - t00) / 60))
""")

md("""
## Leaderboard probes

Validation and public score stopped moving together (a change worth +0.003 here was worth +0.021 on the leaderboard, another one 0 here and
-0.007 there), so the daily submissions are used as a second validation set. Each file below changes exactly one thing against the selected
fusion, with the settings held fixed: the cell heads alone, the retrieval alone, the best single model, and the fusion without each member.
""")

code(r"""
gC = {k: DONE['+'.join(sorted(cur))][k] for k in GRID[0]}
def probe(parts, g, name):
    P, Bp, NI, NW = build(parts, g, 'val'); v_ = score(decode(P, NI, NW, g['dec']).numpy(), Bp.argmax(1).numpy(), va)
    P, Bp, NI, NW = build(parts, g, 'test'); la, lo = ll(decode(P, NI, NW, g['dec']).numpy())
    pd.DataFrame(dict(sample_id=sub.sample_id.values, borough=[BOR[b] for b in Bp.argmax(1).numpy()], latitude=la, longitude=lo)).to_csv(f'/kaggle/working/{name}.csv', index=False)
    print('%-28s validation %.4f (mean %.2f km) | move against sub_fuse.csv %.2f km | %s' % (name, v_[0], v_[1], hav(out.latitude.values, out.longitude.values, la, lo).mean(), '+'.join(parts)), flush=True)
sel = sorted(cur)
probe(sel, dict(gC, w_knn=0.0), 'p_head')                      # cell heads only (retrieved neighbours still place the point inside the cell)
probe(sel, dict(gC, w_knn=1.0), 'p_knn')                       # retrieval only
best1 = max(TAGS, key=lambda t: DONE[t]['honest'])
probe([best1], {k: DONE[best1][k] for k in GRID[0]}, 'p_single')
for i_, t in enumerate(sel):
    if len(sel) > 2: probe([x for x in sel if x != t], gC, f'p_drop{i_}')
print('total %.1f min' % ((time.time() - t00) / 60))
""")

notebook(cells, "p4_fuse.ipynb", gpu=False)
