"""Pilot: heading over time of a clip from a pretrained camera-pose model (Pi3X or VGGT), nothing trained.
Frames: top ROWS of the 640x360 picture (no car body), every STEP-th frame, in windows of WIN frames that share OVER
frames; yaw step = rotation about the camera's down axis between neighbouring frames, steps of shared frames averaged.
Check against the telemetry heading on N val_unseen clips: end-heading error and mean error along the clip (deg).
Run: MODEL=pi3x ROWS=160 STEP=2 N=120 python yawp.py out.pkl   (out.pkl: clip_id -> (t_s, yaw_rad cumulative))"""
import os, subprocess, sys, time
import numpy as np, pandas as pd, torch

E = os.environ.get
MODEL, ROWS, STEP, N, WIN, OVER = E('MODEL', 'pi3x'), int(E('ROWS', 160)), int(E('STEP', 2)), int(E('N', 120)), int(E('WIN', 64)), int(E('OVER', 16))
W = 644; H = round(ROWS * W / 640 / 14) * 14
VID = E('VID', '/scratch/%s/p5/in/tc/train_640' % E('USER'))
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

if MODEL == 'vggt':
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    net = VGGT.from_pretrained('facebook/VGGT-1B').to(dev).eval()
    def rot(x):                                              # x [n,3,H,W] in 0..1 -> camera-to-world rotations [n,3,3]
        ext, _ = pose_encoding_to_extri_intri(net(x[None])['pose_enc'].float(), x.shape[-2:])
        return ext[0, :, :3, :3].transpose(1, 2)
else:
    from pi3.models.pi3x import Pi3X
    net = Pi3X.from_pretrained('yyfz233/Pi3X').to(dev).eval()
    rot = lambda x: net(x[None])['camera_poses'][0, :, :3, :3].float()


def frames(path):
    raw = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', path, '-vf', f'crop=640:{ROWS}:0:0,scale={W}:{H}', '-f', 'rawvideo',
                          '-pix_fmt', 'rgb24', '-'], capture_output=True).stdout
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(-1, H, W, 3)[::STEP]


def yaw(x):
    """x uint8 [n,H,W,3] -> cumulative yaw [n] (rad, right turn positive)."""
    n = len(x); tot, cnt = np.zeros(n - 1), np.zeros(n - 1)
    for a in range(0, max(n - OVER, 1), WIN - OVER):
        b = min(a + WIN, n)
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == 'cuda'):
            R = rot(x[a:b].to(dev).permute(0, 3, 1, 2).float() / 255)
        Rr = R[:-1].transpose(1, 2) @ R[1:]                  # frame k+1 seen from frame k
        tot[a:b - 1] += torch.atan2(Rr[:, 0, 2], Rr[:, 2, 2]).cpu().numpy(); cnt[a:b - 1] += 1
        if b == n: break
    return np.r_[0, np.cumsum(tot / np.maximum(cnt, 1))]


if __name__ == '__main__':
    split, tel = pd.read_csv('data/split.csv', index_col=0), pd.read_pickle('data/tel.pkl')
    ids = split[split.fold == E('FOLD', 'val_unseen')].sample(N, random_state=4699).index
    tel, out, rows, t0 = dict(tuple(tel[tel.clip_id.isin(ids)].groupby('clip_id'))), {}, [], time.time()
    for i, c in enumerate(ids):
        y = yaw(frames(f'{VID}/{c}.mp4')); t = np.arange(len(y)) * STEP / 25
        g = tel[c]; h = np.unwrap(np.deg2rad(g.heading_deg.to_numpy())); h = np.interp(t, g.t_s, h - h[0])
        out[c] = (t.astype('f4'), y.astype('f4')); rows.append((c, len(y), h[-1], y[-1], np.abs(y - h).mean(), np.abs(y + h).mean()))
        if i % 20 == 0: print(i, len(y), f'{time.time() - t0:.0f}s', np.rad2deg(rows[-1][2:]).round(1), flush=True)
    pd.to_pickle(out, sys.argv[1])
    r = pd.DataFrame(rows, columns=['clip_id', 'n', 'true', 'pred', 'mae', 'mae_flip']).set_index('clip_id'); r.to_csv(sys.argv[1] + '.csv')
    sign = 1 if r.mae.mean() < r.mae_flip.mean() else -1
    gain = (r.true * r.pred).sum() / (r.pred ** 2).sum()
    d = np.rad2deg
    print(f'{MODEL} rows {ROWS} step {STEP}: n={len(r)} {(time.time() - t0) / len(r):.2f} s/clip sign {sign} gain {gain:.3f}')
    print(f'end-heading error deg median {d((sign * r.pred - r.true).abs().median()):.2f} mean {d((sign * r.pred - r.true).abs().mean()):.2f}'
          f' | with gain: median {d((gain * r.pred - r.true).abs().median()):.2f} | mean error along clip median {d(np.minimum(r.mae, r.mae_flip).median()):.2f}'
          f' | corr of total turn {np.corrcoef(r.true, r.pred)[0, 1]:.3f}')
