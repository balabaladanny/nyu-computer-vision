"""Pilot: does training the image backbone on the frame positions beat the frozen features? (same clips, same GRU head)
python ft.py cache       -> /kaggle/tmp/rgb.u8 uint8 [frames, 144, 448, 3] (5 fps, top 200 rows, as features.py) + ft.csv
                            for N_TRAIN train and N_SEEN val_seen clips
MODEL=<timm name> python ft.py <name>  -> <name>_base/feat_train.npy (frozen model) and <name>_ft/feat_train.npy (after
training the last BLOCKS blocks on the place bin + speed of single frames, train clips only). loc_head.py scores both."""
import glob, os, sys, time
os.environ.update(H='144', W='448')
import numpy as np, pandas as pd, timm, torch, torch.nn.functional as F
from features import Clips, MEAN, STD, H, W
from score import load_maps, load_truth
from loc_head import frame_table, BIN, VS, FPS

E = os.environ.get
RGB, N = '/kaggle/tmp/rgb.u8', dict(train=int(E('N_TRAIN', 2500)), val_seen=int(E('N_SEEN', 600)))
MODEL, BLOCKS, EPOCHS, LR, BATCH = E('MODEL'), int(E('BLOCKS', 4)), int(E('FT_EPOCHS', 3)), float(E('LR', 3e-5)), 64

if sys.argv[1] == 'cache':
    have = {os.path.basename(f)[:-4]: f for f in glob.glob('/kaggle/input/**/train_640/*.mp4', recursive=True)}
    split = pd.read_csv('data/split.csv', index_col=0)
    split = split[split.index.isin(have)]
    ids = np.concatenate([split[split.fold == f].sample(min(n, (split.fold == f).sum()), random_state=4699).index for f, n in N.items()])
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
fr = frame_table('ft.csv', tel, FPS)
nb = np.array([int(np.ceil(m['L'] / BIN)) for m in maps.values()])               # labels as in loc_head.py
off = np.r_[0, np.cumsum(nb)[:-1]]
k = pd.Categorical(truth.track.reindex(fr.clip_id), categories=list(maps)).codes
L = np.array([m['L'] for m in maps.values()])[k]
y = torch.from_numpy(off[k] + np.minimum(np.nan_to_num(fr.frac.to_numpy()) * L // BIN, nb[k] - 1)).long().cuda()
v = torch.from_numpy(np.concatenate([np.gradient(g) * FPS for g in np.split((fr.frac.ffill() * L).to_numpy(), idx.start.to_numpy()[1:])]) / VS).float().cuda()
lo, hi = torch.from_numpy(off[k]).cuda(), torch.from_numpy(off[k] + nb[k] - 1).cuda()
ti = np.flatnonzero((pd.read_csv('data/split.csv', index_col=0).fold.reindex(fr.clip_id) == 'train').to_numpy() & fr.frac.notna().to_numpy())

Hm = H // int(MODEL.split('patch')[1][:2]) * int(MODEL.split('patch')[1][:2])    # rows that fit the patch size: 140 or 144
model = timm.create_model(MODEL, pretrained=True, img_size=(Hm, W)).cuda()
mean, std = [torch.tensor(c).view(1, 3, 1, 1).cuda() * 255 for c in (MEAN, STD)]


def embed(i):
    """Frames i (sorted) -> [CLS, mean patch token] as in features.py."""
    tok = model.forward_features((torch.from_numpy(np.array(X[i])).cuda()[:, :Hm].permute(0, 3, 1, 2).float() - mean) / std)
    return torch.cat([tok[:, 0], tok[:, model.num_prefix_tokens:].mean(1)], 1)


def save(out):
    model.eval()
    with torch.no_grad(), torch.autocast('cuda'):
        f = np.concatenate([embed(slice(i, i + 256)).half().cpu().numpy() for i in range(0, len(X), 256)])
    os.makedirs(out), np.save(f'{out}/feat_train.npy', f), idx.to_csv(f'{out}/feat_train.csv', index=False)
    print(f'DONE {out} {f.shape} {time.time() - t0:.0f}s', flush=True)


t0 = time.time()
save(sys.argv[1] + '_base')
head = torch.nn.Linear(2 * model.num_features, int(nb.sum()) + 1).cuda()
for p in model.parameters():
    p.requires_grad = False
train = [p for b in [*model.blocks[-BLOCKS:], model.norm] for p in b.parameters()]
for p in train:
    p.requires_grad = True
opt = torch.optim.AdamW([dict(params=train), dict(params=head.parameters())], weight_decay=0.05)
steps = EPOCHS * len(ti) // BATCH
sched = torch.optim.lr_scheduler.OneCycleLR(opt, [LR, 1e-3], total_steps=steps)
scaler, rng = torch.cuda.amp.GradScaler(), np.random.default_rng(4699)
model.train()
for step in range(steps):
    i = np.sort(rng.choice(ti, BATCH, replace=False))
    with torch.autocast('cuda'):
        o = head(embed(i))
        out = o[:, :-1]
        loss = .6 * F.cross_entropy(out, y[i]) + .2 * F.cross_entropy(out, (y[i] - 1).maximum(lo[i])) \
             + .2 * F.cross_entropy(out, (y[i] + 1).minimum(hi[i])) + 5 * F.smooth_l1_loss(o[:, -1].float(), v[i])
    opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    if step % 200 == 0:
        print(f'step {step}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f}s', flush=True)
save(sys.argv[1] + '_ft')
