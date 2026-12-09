"""Speed from the engine sound. The clips carry the onboard sound track (48 kHz AAC).
Sound -> log-mel spectrogram at 50 frames/s (= the telemetry rate) -> small conv + GRU -> speed at every frame.
Trained on the train-fold clips, tested on val_seen and val_unseen (never-trained tracks).
Pilot (986 train clips): unseen-track clip distance error median 4.0% (video odometry: 8.4%).
Run after AUDIO=1 transcode.py and labels.py: python audio_speed.py
-> mel_{train,validation}.npy/.csv (cached spectrograms), aspeed.pkl (clip -> predicted speed in m/s at 50 Hz, all clips)
FINAL=1 trains on every labelled clip (no validation); spectrograms already cached under /kaggle/input are reused."""
import glob, os, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch, torch.nn as nn, torchaudio

SR, HOP, MELS, WIN, EPOCHS, BATCH, SEED, VS = 16000, 320, 96, 250, 30, 32, 4699, 50.0   # WIN = 5 s of frames
torch.manual_seed(SEED), np.random.seed(SEED)
dev, FINAL = 'cuda' if torch.cuda.is_available() else 'cpu', bool(os.environ.get('FINAL'))
mel = torchaudio.transforms.MelSpectrogram(SR, n_fft=2048, hop_length=HOP, n_mels=MELS, f_min=40, f_max=4000)


def logmel(path):
    """Sound track of one clip -> [frames, MELS] log-mel, one frame per 20 ms."""
    pcm = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', path, '-ac', '1', '-ar', str(SR), '-f', 's16le', '-'], capture_output=True).stdout
    x = torch.from_numpy(np.frombuffer(pcm, '<i2').astype('f4') / 32768)
    return torch.log(mel(x) + 1e-5).T


class Net(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(MELS, d, 5, padding=2), nn.GELU(), nn.Conv1d(d, d, 5, padding=2), nn.GELU())
        self.gru, self.out = nn.GRU(d, d, 2, batch_first=True, bidirectional=True), nn.Linear(2 * d, 1)

    def forward(self, x):                                   # [B, T, MELS] -> speed [B, T]
        return self.out(self.gru(self.conv(x.transpose(1, 2)).transpose(1, 2))[0])[..., 0]


tel = pd.read_pickle('data/tel.pkl')
split = pd.read_csv('data/split.csv', index_col=0)
speed = {c: g.speed_mps.to_numpy() for c, g in tel.groupby('clip_id', sort=False)}


def cache(name):
    """All sound tracks of one split -> clip ids, list of log-mels; saved as mel_{name}.npy (float16) + .csv (clip_id, n)."""
    old = glob.glob(f'/kaggle/input/**/mel_{name}.npy', recursive=True)
    if old:
        idx = pd.read_csv(old[0][:-3] + 'csv')
        return list(idx.clip_id), list(torch.from_numpy(np.load(old[0]).astype('f4')).split(idx.n.tolist()))
    files = sorted(glob.glob(f'{name}_audio/*.m4a'))
    with ThreadPoolExecutor(4) as pool:
        mels = list(pool.map(logmel, files))
    ids = [os.path.basename(f)[:-4] for f in files]
    np.save(f'mel_{name}.npy', torch.cat(mels).numpy().astype('f2'))
    pd.DataFrame(dict(clip_id=ids, n=[len(m) for m in mels])).to_csv(f'mel_{name}.csv', index=False)
    return ids, mels


ids, X = cache('train')
test_ids, XT = cache('validation')
V = [torch.from_numpy(speed[c][:len(x)]).float().to(dev) / VS for c, x in zip(ids, X)]
X = [x[:len(v)] for x, v in zip(X, V)]
fold = split.fold[ids].to_numpy()
mu, sd = torch.cat(X).mean(0), torch.cat(X).std(0)
X, XT = [((x - mu) / sd).to(dev) for x in X], [((x - mu) / sd).to(dev) for x in XT]
print('clips per fold:', pd.Series(fold).value_counts().to_dict(), '| test clips:', len(XT), flush=True)

tr = [i for i in np.flatnonzero((fold == 'train') | FINAL) if len(X[i]) >= WIN]
model = Net().to(dev)
steps = EPOCHS * (len(tr) // BATCH)
opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.05)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
for step in range(steps):
    b = np.random.choice(tr, BATCH)
    s = [np.random.randint(0, len(X[i]) - WIN + 1) for i in b]
    x, v = torch.stack([X[i][j:j + WIN] for i, j in zip(b, s)]), torch.stack([V[i][j:j + WIN] for i, j in zip(b, s)])
    loss = nn.functional.smooth_l1_loss(model(x), v)
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if step % 1000 == 0:
        print(f'step {step}/{steps} loss {loss.item():.4f}', flush=True)

model.eval()
for name in [] if FINAL else ['val_seen', 'val_unseen']:
    if not (fold == name).any():
        continue
    p, t, d = [], [], []
    for i in np.flatnonzero(fold == name):
        with torch.no_grad():
            a, b = model(X[i][None])[0].cpu().numpy() * VS, V[i].cpu().numpy() * VS
        p.append(a), t.append(b), d.append(a.sum() / b.sum() - 1)                 # clip distance error
    p, t, d = np.concatenate(p), np.concatenate(t), np.array(d)
    print(f'{name}: {len(d)} clips | speed per frame: corr {np.corrcoef(p, t)[0, 1]:.3f}, RMSE {np.sqrt(((p - t) ** 2).mean()):.2f} m/s '
          f'(mean speed {t.mean():.1f}) | clip distance error: median |%| {100 * np.median(np.abs(d)):.2f}, 90% {100 * np.quantile(np.abs(d), .9):.2f}, bias {100 * d.mean():+.2f}%')
with torch.no_grad():
    pd.to_pickle({c: model(x[None])[0].cpu().numpy() * VS for c, x in zip(ids + test_ids, X + XT)}, 'aspeed.pkl')
