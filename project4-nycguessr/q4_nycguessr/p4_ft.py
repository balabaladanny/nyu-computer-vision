import os, glob, time, math, traceback
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score

BACKBONE = os.environ.get('P4_BACKBONE', 'sclipfull')          # 'dinob' = DINOv2 ViT-B/14, all layers trained | 'sclip' = StreetCLIP ViT-L/14, last 6 blocks trained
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
JITTER, CONTRAST = True, 0.5     # colour jitter on/off | weight of the neighbour-contrastive loss (0 = off)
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
