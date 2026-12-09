"""Stage 4b: learned appearance localisation on the cached DINOv2 features (seen tracks).
A small GRU reads the 5 fps frame features of a clip and classifies every frame into a place bin: all tracks are cut
into BIN m bins and laid end to end, so one softmax answers "which track" and "where on it" together. A second output
regresses the speed along the map at every frame; the answer is the integrated speed, shifted and scaled to fit the
frame positions (tried and dropped: monotone fit of the positions .911, track-typical speed profile .910, this .919).
Run on Kaggle after features.py: BIN=10 python loc_head.py   -> prints val_seen / val_unseen scores (N_MODELS=4: average of 4 heads)
FINAL=1 BIN=10 python loc_head.py trains on every train clip instead and writes pred_val.csv for the test clips.
PSEUDO=pseudo.csv HOLD=j trains on clips with guessed positions (chain.py) only, and predicts the j-th fifth of them;
with TEST=1 those are test clips (no truth): the predictions go to pseudo_pred<diag><j>.csv instead of being scored.
DIAG=,mix,aud_a1 decodes also with the speed heard in the sound (aud) or its mean with the head's own (mix); a1 = the
distance is not rescaled to the frame positions. With FINAL=1 each decode gets its own pred_val<diag>.csv.
Every prediction also writes frames_<name><diag>.csv (clip_id, k, track, frac, conf): the place of every frame, which
can be fed back as PSEUDO. SELF=1 with PSEUDO trains on the labelled clips as well (self-training on the test clips)."""
import glob, os, zlib
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from score import load_maps, load_truth, score, report, PATH_T, PCOLS

BIN, FINAL, PSEUDO = float(os.environ.get('BIN', 20)), bool(os.environ.get('FINAL')), os.environ.get('PSEUDO')
N_MODELS, TEST, SELF = int(os.environ.get('N_MODELS', 1)), bool(os.environ.get('TEST')), bool(os.environ.get('SELF'))
FPS, ROOT = float(os.environ.get('FPS', 5)), os.environ.get('ROOT', '/kaggle/input')   # frame rate and place of the cached features
DIAG = os.environ.get('DIAG', '').split(',')                # decodes: aud / mix = speed from the sound, a1 = no rescale
HOLD, FOLDS = int(os.environ.get('HOLD', 0)), 5            # with PSEUDO: this fifth of the pseudo clips is predicted, not trained on
WIN, EPOCHS, BATCH, SEED, VS = int(5 * FPS), int(os.environ.get('EPOCHS', 40)), 64, 4699, 50.0   # WIN = 5 s of frames, the shortest clip; VS = speed unit (m/s)
FEATS = sorted(f for f in glob.glob(f'{ROOT}/**/feat_*.npy', recursive=True)                # one or more cached feature files
               if ('feat_validation' in f) == TEST or TEST and SELF)


class Head(nn.Module):
    def __init__(self, d_in, n_out, d=384):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(0.2), nn.Linear(d_in, d), nn.GELU())
        self.gru = nn.GRU(d, d, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.out = nn.Linear(2 * d, n_out + 1)                # place bins + speed

    def forward(self, x):
        return self.out(self.gru(self.inp(x))[0])


def frame_table(feat_csv, tel, fps):
    """One row per cached frame: clip_id, k, t (s) and its true track_fraction (NaN without telemetry)."""
    idx = pd.read_csv(feat_csv)
    fr = pd.DataFrame(dict(clip_id=np.repeat(idx.clip_id.to_numpy(), idx.n), k=np.concatenate([np.arange(n) for n in idx.n])))
    fr['t'] = fr.k / fps
    f = tel.assign(k=tel.groupby('clip_id').cumcount() / (50 / fps)).set_index(['clip_id', 'k']).track_fraction   # frame k = telemetry row 10k
    fr['frac'] = f.reindex(pd.MultiIndex.from_frame(fr[['clip_id', 'k']].astype({'k': float}))).to_numpy()
    return fr


def sound_speed(diag, cid, n):
    """Speed heard in the sound at the n cached frames of a clip, when the decode asks for it."""
    return np.interp(np.arange(n) / FPS, np.arange(len(A[cid])) / 50, A[cid]) if 'aud' in diag or 'mix' in diag else None


def row(m, s):
    """Metres along map m at [start, end, six path times] -> [fraction_start, fraction_end, x1..y6]."""
    F = np.linspace(0, 1, len(m['s']))
    f = np.clip(np.interp(s, m['s'], F), 0, 1)
    return [f[0], max(f[1], f[0]), *np.stack([np.interp(f[2:], F, m['xy'][:, 0]), np.interp(f[2:], F, m['xy'][:, 1])], 1).ravel()]


def decode(out, t, dur, off, nb, maps, diag='', alt=None):
    """Frame outputs [T, bins+1] of one clip -> [track, start, end, six points], confidence, per-frame columns (lap fraction, raw outputs).
    The frame positions fix where the clip is; the integrated speed output gives the smooth timing in between."""
    names, logp, v = list(maps), out[:, :-1].log_softmax(1), out[:, -1].cpu().numpy() * VS
    mass = torch.stack([logp[:, o:o + n].logsumexp(1) for o, n in zip(off, nb)], 1)        # [T, tracks]
    k = int(mass.sum(0).argmax())
    m, p = maps[names[k]], logp[:, off[k]:off[k] + nb[k]].exp()
    c = p.argmax(1, keepdim=True)                                                          # soft-argmax around the peak
    w = p * ((torch.arange(nb[k], device=p.device)[None] - c).abs() * BIN <= 60)
    pos = ((w * (torch.arange(nb[k], device=p.device) + .5)).sum(1) / w.sum(1) * BIN).cpu().numpy()   # metres per frame
    raw = dict(pos=pos, v=v, snd=alt, dur=dur)              # per frame: metres along the lap, head speed, sound speed; clip seconds
    if alt is not None:
        v = (v + alt) / 2 if 'mix' in diag else alt
    te, ve, tq = np.r_[t, dur], np.r_[v, v[-1]], np.r_[0, dur, PATH_T * dur]
    D = np.r_[0, np.cumsum((ve[1:] + ve[:-1]) / 2 * np.diff(te))]                          # distance since frame 0
    a = 1 if 'a1' in diag else np.clip(np.polyfit(D[:-1], pos, 1)[0], .8, 1.25)                                   # predicted speed is a few % off
    s0 = np.median(pos - a * D[:-1])
    return [names[k], *row(m, s0 + a * np.interp(tq, te, D))], float(mass[:, k].exp().mean()), dict(frac=np.clip((s0 + a * D[:-1]) / m['L'], 0, 1), **raw)


if __name__ == '__main__':
    torch.manual_seed(SEED), np.random.seed(SEED)
    maps = load_maps()
    truth, tel = load_truth()
    split = pd.read_csv('data/split.csv', index_col=0)
    nb = [int(np.ceil(m['L'] / BIN)) for m in maps.values()]
    off = np.r_[0, np.cumsum(nb)[:-1]]
    idx = pd.concat([pd.read_csv(f[:-4] + '.csv') for f in FEATS], ignore_index=True)
    idx['start'] = np.r_[0, np.cumsum(idx.n)[:-1]]
    idx.to_csv('feat_all.csv', index=False)
    fr, idx = frame_table('feat_all.csv', tel, FPS), idx.drop_duplicates('clip_id').set_index('clip_id')   # shards overlap a little
    track, ps = truth.track.reindex(fr.clip_id).to_numpy(), []
    if PSEUDO:                                             # unlabelled tracks: positions guessed by chain.py
        hit = pd.read_csv(PSEUDO).set_index(['clip_id', 'k']).reindex(pd.MultiIndex.from_frame(fr[['clip_id', 'k']]))
        use, ps = hit.frac.notna().to_numpy(), hit.index.get_level_values(0)[hit.frac.notna()].unique()
        track[use], fr.loc[use, 'frac'] = hit.track[use], hit.frac[use].to_numpy()
    k = pd.Categorical(track, categories=list(maps)).codes
    L = np.array([m['L'] for m in maps.values()])[k]
    y = torch.from_numpy(off[k] + np.minimum(np.nan_to_num(fr.frac.to_numpy()) * L // BIN, np.array(nb)[k] - 1)).long().cuda()
    fr['m'] = fr.frac.ffill() * L                                                          # metres along the lap
    v = torch.from_numpy(np.concatenate([np.gradient(g) * FPS for g in np.split(fr.m.to_numpy(), idx.start.to_numpy()[1:])]) / VS).float().cuda()
    lo, hi = torch.from_numpy(off[k]).cuda(), torch.from_numpy(off[k] + np.array(nb)[k] - 1).cuda()
    X = torch.cat([torch.from_numpy(np.load(f)) for f in FEATS]).cuda()                                 # float16, all frames on the GPU
    A = pd.read_pickle(os.environ.get('ASPEED') or glob.glob(f'{ROOT}/**/aspeed.pkl', recursive=True)[0]) if 'aud' in str(DIAG) or 'mix' in str(DIAG) else {}
    fold = split.fold.reindex(idx.index)
    tr = idx[((fold == 'train') | (FINAL | TEST) & fold.notna()).to_numpy() & (idx.n >= WIN).to_numpy()]
    if os.environ.get('DROP'):                             # pilot: never train on these clips (cars held out, cars.py)
        tr = tr[~tr.index.isin(pd.read_csv(os.environ['DROP']).clip_id)]
    if PSEUDO:                                             # a clip must not learn its own guess: train on the other folds only
        held = idx.index.isin(ps) & (np.array([zlib.crc32(c.encode()) for c in idx.index]) % FOLDS == HOLD)
        tr = pd.concat([tr[~tr.index.isin(ps)][:len(tr) * SELF], idx[idx.index.isin(ps) & ~held & (idx.n >= WIN).to_numpy()]])
        fold = pd.Series(np.where(held, 'held', ''), idx.index)

    wt = np.ones(len(tr))                                  # equal weights; passed on only to keep the same random draws
    models = []
    for seed in range(N_MODELS):                           # same data, different initialisation and windows
        torch.manual_seed(SEED + seed), np.random.seed(SEED + seed)
        model = Head(X.shape[1], sum(nb)).cuda()
        opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.05)
        steps = EPOCHS * (len(tr) // BATCH)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
        scaler = torch.cuda.amp.GradScaler()
        for step in range(steps):
            c = tr.sample(BATCH, weights=wt, random_state=step + 100000 * seed)
            s = torch.from_numpy(c.start.to_numpy() + np.random.randint(0, c.n.to_numpy() - WIN + 1)).cuda()
            i = s[:, None] + torch.arange(WIN, device='cuda')                                  # random 5 s window per clip
            with torch.autocast('cuda'):
                o = model(X[i].float()).flatten(0, 1)
                out = o[:, :-1]
                yy, a, b = y[i].flatten(), lo[i].flatten(), hi[i].flatten()
                loss = .6 * F.cross_entropy(out, yy) + .2 * F.cross_entropy(out, (yy - 1).maximum(a)) \
                     + .2 * F.cross_entropy(out, (yy + 1).minimum(b)) \
                     + 5 * F.smooth_l1_loss(o[:, -1].float(), v[i].flatten())                  # neighbours share the label
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            if step % 500 == 0:
                print(f'model {seed} step {step}/{steps} loss {loss.item():.3f}', flush=True)
        models.append(model.eval())
    model = lambda x: torch.stack([m(x) for m in models]).mean(0)                          # average the frame outputs

    for name, diag in [] if FINAL else [('held', d) for d in DIAG] if PSEUDO else [(f, d) for d in DIAG for f in ['val_seen', 'val_unseen']]:
        if not (fold == name).any():                       # pilot on a few tracks: no clips of this fold
            continue
        rows, conf, frames = {}, {}, []
        for cid, r in idx[(fold == name).to_numpy()][['start', 'n'] + ['frames'] * TEST].astype(int).iterrows():
            with torch.no_grad(), torch.autocast('cuda'):
                out = model(X[r.start:r.start + r.n][None].float())[0].float()
            dur = (2 * r.frames - 1) / 50 if TEST else truth.duration_s[cid]
            rows[cid], conf[cid], f = decode(out, np.arange(r.n) / FPS, dur, off, nb, maps, diag, sound_speed(diag, cid, r.n))
            frames.append(pd.DataFrame(dict(clip_id=cid, k=np.arange(r.n), track=rows[cid][0], conf=conf[cid], **f)))
        pd.concat(frames).to_csv(f'frames_{name}{diag}{HOLD}.csv', index=False)
        pred = pd.DataFrame.from_dict(rows, orient='index', columns=['track', 'fraction_start', 'fraction_end'] + PCOLS)
        if TEST:
            pred.assign(conf=pd.Series(conf)).rename_axis('clip_id').to_csv(f'pseudo_pred{diag}{HOLD}.csv')
            continue
        res = score(pred, truth.loc[pred.index], maps).assign(conf=pd.Series(conf))
        pred.assign(conf=res.conf).rename_axis('clip_id').to_csv(f'{name}_{diag}.csv')
        report(res, f'GRU bin {BIN:.0f}, {name} {diag}')
        res.to_pickle(f'head_{name}{diag}{HOLD}.pkl')

    if FINAL:                                              # test clips: no duration given, 25 fps frame count -> seconds
        files = sorted(glob.glob(f'{ROOT}/**/feat_validation*.npy', recursive=True))
        vi = pd.concat([pd.read_csv(f[:-4] + '.csv') for f in files], ignore_index=True)
        vi['start'], Xv, rows = np.r_[0, np.cumsum(vi.n)[:-1]], torch.cat([torch.from_numpy(np.load(f)) for f in files]).cuda(), {d: {} for d in DIAG}
        frames = {d: [] for d in DIAG}
        for r in vi.itertuples():
            with torch.no_grad(), torch.autocast('cuda'):
                out = model(Xv[r.start:r.start + r.n][None].float())[0].float()
            for diag in DIAG:
                d, conf, f = decode(out, np.arange(r.n) / FPS, (2 * r.frames - 1) / 50, off, nb, maps, diag, sound_speed(diag, r.clip_id, r.n))
                frames[diag].append(pd.DataFrame(dict(clip_id=r.clip_id, k=np.arange(r.n), track=d[0], conf=conf, **f)))
                rows[diag][r.clip_id] = d + [conf]
        for diag in DIAG:
            pd.DataFrame.from_dict(rows[diag], orient='index', columns=['track', 'fraction_start', 'fraction_end'] + PCOLS + ['conf']) \
                .rename_axis('clip_id').to_csv(f'pred_val{diag}.csv')
            pd.concat(frames[diag]).to_csv(f'frames_val{diag}.csv', index=False)
        rows = rows[DIAG[0]]
        print('test clips', len(rows), 'conf quantiles 5/10/15/20/30/50%', np.quantile([v[-1] for v in rows.values()], [.05, .1, .15, .2, .3, .5]).round(3))
