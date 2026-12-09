"""Full run of the ft.py pilot (frozen .881 -> trained .912 on val_seen): train the last BLOCKS blocks of the DINOv2
of features.py on the place bin + speed of single frames, one frame per second of every train-fold clip, same
preprocessing as features.py. The val folds are never seen, so every later validation stays honest.
python ftw.py cache   -> /kaggle/tmp/rgb1.u8 uint8 [frames, 140, 448, 3] + ft.csv   (N_CLIPS=80: short trial)
python ftw.py train   -> ft.pt (weights; featw.py = features.py with these weights)"""
import glob, os, sys, time
os.environ['EVERY'] = '25'                                 # 1 frame per second: frame k = telemetry row 50k
import numpy as np, pandas as pd, timm, torch, torch.nn.functional as F
from features import Clips, MEAN, STD, H, W, MODEL
from score import load_maps, load_truth
from loc_head import frame_table, BIN, VS

E = os.environ.get
RGB, BLOCKS, EPOCHS, LR, BATCH = '/kaggle/tmp/rgb1.u8', int(E('BLOCKS', 4)), int(E('FT_EPOCHS', 3)), float(E('LR', 3e-5)), 64

if sys.argv[1] == 'cache':
    have = {os.path.basename(f)[:-4]: f for f in glob.glob('/kaggle/input/**/train_640/*.mp4', recursive=True)}
    split = pd.read_csv('data/split.csv', index_col=0)
    ids = split.index[(split.fold == 'train') & split.index.isin(have)][:int(E('N_CLIPS', 0)) or None]
    counts, n25, t0 = [], [], time.time()
    os.makedirs('/kaggle/tmp', exist_ok=True)
    with open(RGB, 'wb') as out:
        for x, n in torch.utils.data.DataLoader(Clips([have[c] for c in ids]), batch_size=None, num_workers=4):
            out.write(x.numpy().tobytes()), counts.append(len(x)), n25.append(int(n))
    pd.DataFrame(dict(clip_id=ids, start=np.r_[0, np.cumsum(counts)[:-1]], n=counts, frames=n25)).to_csv('ft.csv', index=False)
    sys.exit(print(f'DONE cache {len(ids)} clips, {sum(counts)} frames, {time.time() - t0:.0f}s'))

idx = pd.read_csv('ft.csv')
X = np.memmap(RGB, np.uint8, 'r', shape=(int(idx.n.sum()), H, W, 3))
maps, (truth, tel) = load_maps(), load_truth()
fr = frame_table('ft.csv', tel, 1)
nb = np.array([int(np.ceil(m['L'] / BIN)) for m in maps.values()])               # labels as in loc_head.py
off = np.r_[0, np.cumsum(nb)[:-1]]
k = pd.Categorical(truth.track.reindex(fr.clip_id), categories=list(maps)).codes
L = np.array([m['L'] for m in maps.values()])[k]
y = torch.from_numpy(off[k] + np.minimum(np.nan_to_num(fr.frac.to_numpy()) * L // BIN, nb[k] - 1)).long().cuda()
sp = tel.assign(k=tel.groupby('clip_id').cumcount() / 50).set_index(['clip_id', 'k']).speed_mps
v = torch.from_numpy(np.nan_to_num(sp.reindex(pd.MultiIndex.from_frame(fr[['clip_id', 'k']].astype({'k': float}))).to_numpy()) / VS).float().cuda()
lo, hi = torch.from_numpy(off[k]).cuda(), torch.from_numpy(off[k] + nb[k] - 1).cuda()
ti = np.flatnonzero(fr.frac.notna().to_numpy())

model = timm.create_model(MODEL, pretrained=True, img_size=(H, W)).cuda()
mean, std = [torch.tensor(c).view(1, 3, 1, 1).cuda() * 255 for c in (MEAN, STD)]
head = torch.nn.Linear(2 * model.num_features, int(nb.sum()) + 1).cuda()
for p in model.parameters():
    p.requires_grad = False
train = [p for b in [*model.blocks[-BLOCKS:], model.norm] for p in b.parameters()]
for p in train:
    p.requires_grad = True
opt = torch.optim.AdamW([dict(params=train), dict(params=head.parameters())], weight_decay=0.05)
steps = EPOCHS * len(ti) // BATCH
sched = torch.optim.lr_scheduler.OneCycleLR(opt, [LR, 1e-3], total_steps=steps)
scaler, rng, t0 = torch.cuda.amp.GradScaler(), np.random.default_rng(4699), time.time()
AUG = float(E('AUG', 0))                                   # camera-mount jitter per frame: zoom, roll, shift, brightness
def aug(x):
    if not AUG: return x
    n, u = len(x), lambda a: (torch.rand(len(x), device=x.device) * 2 - 1) * a * AUG
    s, r = 1 + u(.12), u(.035)                              # zoom +-12%, roll +-2 deg, shift +-4% of width, +-8% of height
    th = torch.stack([torch.stack([s * r.cos(), -s * r.sin() * H / W, u(.08)], 1), torch.stack([s * r.sin() * W / H, s * r.cos(), u(.16)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode='reflection', align_corners=False)
    return x * (1 + u(.2)).view(-1, 1, 1, 1) + u(.1).view(-1, 1, 1, 1)
model.train()
for step in range(steps):
    i = np.sort(rng.choice(ti, BATCH, replace=False))
    with torch.autocast('cuda'):
        tok = model.forward_features(aug((torch.from_numpy(np.array(X[i])).cuda().permute(0, 3, 1, 2).float() - mean) / std))
        o = head(torch.cat([tok[:, 0], tok[:, model.num_prefix_tokens:].mean(1)], 1))   # [CLS, mean patch token] as in features.py
        out = o[:, :-1]
        loss = .6 * F.cross_entropy(out, y[i]) + .2 * F.cross_entropy(out, (y[i] - 1).maximum(lo[i])) \
             + .2 * F.cross_entropy(out, (y[i] + 1).minimum(hi[i])) + 5 * F.smooth_l1_loss(o[:, -1].float(), v[i])
    opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    if step % 200 == 0:
        print(f'step {step}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f}s', flush=True)
torch.save(model.state_dict(), 'ft.pt')
print(f'DONE ft.pt {len(ti)} frames of {len(idx)} clips, {steps} steps, {time.time() - t0:.0f}s')
