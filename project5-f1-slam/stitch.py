"""Links between clips that show the same moment (cut from the same lap with overlap): on the overlap their sound
tracks are the same. Normalised cross-correlation of every pair of clips at every lag, on the frame-to-frame change of
the log-mel ('delta') or on the log-mel minus the clip's own band means ('mean'). On the labelled validation clips the
links are checked against the telemetry (same lap, true lag); the feature and threshold that find the most same-lap
pairs at >= 99% precision are then used for the test clips -> links_validation.csv
(a, b, lag_s = time in a at which b starts, ncc, overlap_s).   Run on Kaggle (GPU) after audio_speed.py: python stitch.py"""
import glob
import numpy as np, pandas as pd, torch

N, MIN, KEEP, CH = 2048, 75, 0.5, 8      # FFT length, least overlap (frames of 20 ms), least ncc kept, clips per batch


def load(name):
    f = glob.glob(f'/kaggle/input/**/mel_{name}.npy', recursive=True)[0]
    idx = pd.read_csv(f[:-3] + 'csv')
    m = torch.from_numpy(np.load(f).astype('f4')).reshape(-1, 24, 4).mean(2)        # 96 -> 24 bands
    return idx, list(m.split(idx.n.tolist()))


def links(idx, clips, feat, keep=KEEP):
    """Every pair of clips with ncc > keep at its best lag."""
    torch.cuda.empty_cache()
    clips = [torch.diff(c, dim=0, prepend=c[:1]) if feat == 'delta' else c - c.mean(0) for c in clips]
    X = torch.nn.utils.rnn.pad_sequence(clips, batch_first=True).transpose(1, 2).cuda()                  # [C, 24, T]
    M = (torch.arange(X.shape[2])[None] < torch.tensor(idx.n.to_numpy())[:, None]).float().cuda()       # [C, T] 1 = sound
    FX, FM, FE = torch.fft.rfft(X, N), torch.fft.rfft(M, N), torch.fft.rfft((X ** 2).sum(1), N)
    back = lambda a, b: torch.fft.irfft(a.conj()[:, None] * b[None], N)             # [i, j, lag]: sum_t a_i(t) b_j(t+lag)
    rows, ar = [], torch.arange(len(idx), device='cuda')
    for i in range(0, len(idx), CH):
        num = torch.fft.irfft((FX[i:i + CH].conj().permute(2, 0, 1) @ FX.permute(2, 1, 0)).permute(1, 2, 0), N)
        ncc = num / (back(FE[i:i + CH], FM) * back(FM[i:i + CH], FE)).clamp(1e-6).sqrt()
        ov = back(FM[i:i + CH], FM)
        ncc[ov < MIN - .5] = -1
        best, lag = ncc.max(2)
        best[ar[None] <= ar[i:i + CH, None]] = -1                                   # each pair once
        a, b = torch.nonzero(best > keep, as_tuple=True)
        l = lag[a, b]
        rows.append(torch.stack([a + i, b, torch.where(l > N // 2, l - N, l), best[a, b], ov[a, b, l]], 1).cpu())
    r, ids = torch.cat(rows).numpy(), idx.clip_id.to_numpy()
    return pd.DataFrame(dict(a=ids[r[:, 0].astype(int)], b=ids[r[:, 1].astype(int)], lag_s=-r[:, 2] / 50, ncc=r[:, 3], overlap_s=r[:, 4] / 50))


split, tel = pd.read_csv('data/split.csv', index_col=0), pd.read_pickle('data/tel.pkl')
idx, clips = load('train')
keep = np.flatnonzero((split.fold.reindex(idx.clip_id) != 'train').to_numpy())      # labelled validation folds
idx, clips = idx.iloc[keep].reset_index(drop=True), [clips[i] for i in keep]
tel = {c: (g.track_fraction.to_numpy(), g.t_s.to_numpy()) for c, g in tel[tel.clip_id.isin(idx.clip_id)].groupby('clip_id')}
g = split.group[idx.clip_id]
total, best = (g.map(g.value_counts()) - 1).sum() / 2, (0, 'delta', .97)             # pairs of these clips from one lap


def true_lag(a, b):                                                                 # time in a at which b starts (or minus)
    (fa, ta), (fb, tb) = tel[a], tel[b]
    return np.interp(fb[0], fa, ta) if fb[0] >= fa[0] else -np.interp(fa[0], fb, tb)


for feat in ['delta', 'mean']:
    L = links(idx, clips, feat)
    print(feat, 'pairs', len(L), flush=True)
    L['same'] = split.group[L.a].to_numpy() == split.group[L.b].to_numpy()
    L['err'] = [abs(true_lag(a, b) - l) if s else np.nan for a, b, l, s in zip(L.a, L.b, L.lag_s, L.same)]
    print(f'{feat}: {len(idx)} clips, {len(L)} pairs with ncc > {KEEP}; ncc of same-lap pairs 5/25/50% {L.ncc[L.same].quantile([.05, .25, .5]).round(3).tolist()}, '
          f'of other pairs 50/99/99.9% {L.ncc[~L.same].quantile([.5, .99, .999]).round(3).tolist()}')
    for th in [.8, .9, .95, .96, .97, .98, .99]:
        d = L[L.ncc > th]
        print(f'  ncc > {th}: {len(d)} links, same lap {d.same.mean():.4f}, found {d.same.sum() / total:.3f} of {total:.0f} same-lap pairs, '
              f'lag error median {d.err.median():.3f} s, 90% {d.err.quantile(.9):.3f} s, clips linked {len(set(d.a) | set(d.b))}', flush=True)
        if d.same.mean() >= .99:
            best = max(best, (d.same.sum(), feat, th))
    L.to_csv(f'links_train_{feat}.csv', index=False)
print('chosen:', best)
pd.read_csv(f'links_train_{best[1]}.csv').query(f'ncc > {best[2]}').to_csv('links_train.csv', index=False)
idx, clips = load('validation')
L = links(idx, clips, best[1], best[2])
L.to_csv('links_validation.csv', index=False)
print(f'test: {len(idx)} clips, {len(L)} links, clips linked {len(set(L.a) | set(L.b))}, overlap median {L.overlap_s.median():.1f} s')
