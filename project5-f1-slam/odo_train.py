"""Stage 5b: odometry from video for tracks never seen in training. A ResNet-18 encodes each 12.5 Hz step (two
stacked gray frames), a GRU smooths over time, the output is distance and heading change per step. The predicted path
is then matched against the maps of the held-out tracks only (the appearance stage says which clips are "not a seen
track"), trying a few distance scales because the predicted distance is a few % off.
Run after odo_cache.py: python odo_train.py"""
import os
import numpy as np, pandas as pd, timm, torch, torch.nn as nn, torch.nn.functional as F
from score import load_maps, load_truth, score, report, six_points, PCOLS
from labels import integrate, HELD_OUT
from locate import Matcher
from odo_cache import H, W, GRAY

WIN, EPOCHS = int(os.environ.get('WIN', 48)), int(os.environ.get('EPOCHS', 12))           # steps per training window
BATCH, CUM = 576 // WIN, float(os.environ.get('CUM', 0))   # CUM: weight of the loss on the heading summed over the window
FINAL = bool(os.environ.get('FINAL'))                      # train on the held-out tracks' clips as well (its score then means nothing)
SCALES = [.88, .92, .96, 1, 1.04, 1.08, 1.12]              # distance scales tried in the map matching
SCALE = torch.tensor([3.8, 0.05]).cuda()                    # typical distance (m) and heading change (rad) per 80 ms


class Odo(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = timm.create_model('resnet18.a1_in1k', pretrained=True, in_chans=2, num_classes=0)
        self.gru = nn.GRU(512, 256, batch_first=True, bidirectional=True)
        self.out = nn.Linear(512, 2)

    def forward(self, x):                                   # x [B, T, 2, h, w] -> [B, T, 2] (ds, dth) in SCALE units
        return self.out(self.gru(self.cnn(x.flatten(0, 1)).view(*x.shape[:2], -1))[0])


def prep(x):
    return x[..., int(os.environ.get('ROW0', 0)):, :].float() / 127.5 - 1         # ROW0: keep only the rows from there down


if __name__ == '__main__':
    torch.manual_seed(4699), np.random.seed(4699)
    maps = load_maps()
    truth, _ = load_truth()
    split = pd.read_csv('data/split.csv', index_col=0)
    lab = np.load('data/labels.npz')
    lstart = dict(zip(lab['clip_id'], zip(lab['start'], lab['n'])))
    idx = pd.read_csv('odo.csv').set_index('clip_id')
    X = np.memmap(GRAY, np.uint8, 'r').reshape(-1, 2, H, W)

    def target(cid, n):                                     # 25 fps labels -> 80 ms steps: sum two consecutive steps
        s, m = lstart[cid]
        y = np.stack([lab['ds'][s:s + m], lab['dth'][s:s + m]], 1)[:2 * n]
        y = np.pad(y, ((0, 2 * n - len(y)), (0, 0)))
        return torch.from_numpy(y.reshape(n, 2, 2).sum(1))

    fold = split.fold.reindex(idx.index)
    tr = idx[((fold == 'train') | FINAL & fold.notna()).to_numpy() & (idx.n >= WIN).to_numpy()]
    model = Odo().cuda()
    opt = torch.optim.AdamW(model.parameters(), 3e-4, weight_decay=0.05)
    steps = EPOCHS * (len(tr) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    scaler = torch.cuda.amp.GradScaler()
    for step in range(steps):
        c = tr.sample(BATCH, random_state=step)
        o = np.random.randint(0, c.n.to_numpy() - WIN + 1)
        x = torch.from_numpy(np.stack([X[s + a:s + a + WIN] for s, a in zip(c.start, o)])).cuda()
        y = torch.stack([target(cid, n)[a:a + WIN] for cid, n, a in zip(c.index, c.n, o)]).cuda() / SCALE
        if np.random.rand() < .5:                           # mirror: a left turn becomes a right turn
            x, y = x.flip(-1), y * torch.tensor([1, -1]).cuda()
        with torch.autocast('cuda'):
            p = model(prep(x)).float()
            loss = F.smooth_l1_loss(p, y) + CUM * F.smooth_l1_loss(p[..., 1].cumsum(1), y[..., 1].cumsum(1))
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        if step % 200 == 0:
            print(f'step {step}/{steps} loss {loss.item():.4f}', flush=True)
        if step == steps // 2 and not FINAL and (fold == 'val_unseen').any():      # stop-loss: heading drift on 300 held-out clips half-way
            model.eval(); d = []
            for cid, r in idx[(fold == 'val_unseen').to_numpy()].iloc[:300].iterrows():
                with torch.no_grad(), torch.autocast('cuda'):
                    p = (model(prep(torch.from_numpy(X[r.start:r.start + r.n].copy()).cuda())[None])[0].float() * SCALE).cpu().numpy()
                d.append(np.abs(np.cumsum(p[:, 1]) - np.cumsum(target(cid, r.n).numpy()[:, 1])).mean())
            print(f'odometry half-way heading drift {np.degrees(np.mean(d)):.1f} deg', flush=True); model.train()
            if np.degrees(np.mean(d)) >= float(os.environ.get('STOP', 99)):
                raise SystemExit('stop-loss')
    torch.save(model.state_dict(), 'odo.pt')

    model.eval()
    for name in [f for f in ['val_seen', 'val_unseen'] if (fold == f).any()]:
        cand = {k: maps[k] for k in (HELD_OUT if name == 'val_unseen' else maps)}        # candidate maps for matching
        M, rows, err, keep = Matcher(cand), {'no scale': {}, 'scale search': {}}, [], {}
        for cid, r in idx[(fold == name).to_numpy()].iterrows():
            with torch.no_grad(), torch.autocast('cuda'):
                p = (model(prep(torch.from_numpy(X[r.start:r.start + r.n].copy()).cuda())[None])[0].float() * SCALE).cpu().numpy()
            y, keep[cid] = target(cid, r.n).numpy(), p.astype('f4')
            err.append([p[:, 0].sum() / y[:, 0].sum() - 1, np.abs(np.cumsum(p[:, 1]) - np.cumsum(y[:, 1])).mean()])
            xy = integrate(np.maximum(p[:, 0], 0), p[:, 1])
            pts = six_points(np.arange(r.n + 1) * 0.08, xy).ravel()
            fits = [M.locate(xy * c) for c in SCALES]
            rows['no scale'][cid] = [*fits[SCALES.index(1)][:3], *pts]
            rows['scale search'][cid] = [*min(fits, key=lambda f: f[3].min())[:3], *pts]
        for k in rows:
            pred = pd.DataFrame.from_dict(rows[k], orient='index', columns=['track', 'fraction_start', 'fraction_end'] + PCOLS)
            res = score(pred, truth.loc[pred.index], maps)
            report(res, f'odometry, {k}, {name}')
        err = np.array(err)
        pd.to_pickle(keep, f'odo_pred_{name}.pkl')            # per-clip (ds, dth) predictions, to tune the matching offline
        print('  distance error: median |%%| %.1f, bias %+.1f%%   heading drift: mean abs %.1f deg   s_path if track right %.3f'
              % (100 * np.median(np.abs(err[:, 0])), 100 * np.median(err[:, 0]), np.degrees(err[:, 1].mean()),
                 res.s_path[res.track == 1].mean()))
