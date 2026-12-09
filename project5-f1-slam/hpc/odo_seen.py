"""Odometry steps (metres, radians per 80 ms) on CPU for every test clip and the held-car train clips, with a trained
model of odo_train.py (ResNet-18 per frame pair + GRU). One array task does every NPART-th clip.
python odo_seen.py odo.pt out_dir   -> out_dir/odo_<task>.pkl {clip_id: [steps, 2]}"""
import glob, os, subprocess, sys, time
import pandas as pd, timm, torch, torch.nn as nn

H, W, R = 144, 256, '/scratch/cl8806/p5'
PART, NPART = int(os.environ.get('SLURM_ARRAY_TASK_ID', 0)), int(os.environ.get('NPART', 1))


class Odo(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = timm.create_model('resnet18.a1_in1k', pretrained=False, in_chans=2, num_classes=0)
        self.gru = nn.GRU(512, 256, batch_first=True, bidirectional=True)
        self.out = nn.Linear(512, 2)

    def forward(self, x):
        return self.out(self.gru(self.cnn(x.flatten(0, 1)).view(*x.shape[:2], -1))[0])


def frames(path):
    raw = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', path, '-vf', f'crop=640:360:0:0,scale={W}:{H}', '-f', 'rawvideo',
                          '-pix_fmt', 'gray', '-'], capture_output=True).stdout
    x = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(-1, H, W)
    return x[:len(x) // 2 * 2].view(-1, 2, H, W)


mp4 = {os.path.basename(f)[:-4]: f for f in glob.glob(f'{R}/in/tc/*_640/*.mp4')}
hc = pd.read_csv(f'{R}/pred/hc_split.csv')
ids = sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{R}/in/tc/validation_640/*.mp4')) + sorted(hc.clip_id[hc.fold == 'val_seen'])
ids = [c for c in ids if c in mp4][PART::NPART]
model = Odo().eval(); model.load_state_dict(torch.load(sys.argv[1], map_location='cpu'))
keep, t0 = {}, time.time()
for i, c in enumerate(ids):
    with torch.no_grad():
        keep[c] = (model(frames(mp4[c]).float()[None] / 127.5 - 1)[0] * torch.tensor([3.8, 0.05])).numpy().astype('f4')
    if i % 100 == 0: print(PART, i, len(ids), len(keep[c]), f'{time.time() - t0:.0f}s', flush=True)
pd.to_pickle(keep, f'{sys.argv[2]}/odo_{PART}.pkl'); print('done', PART, len(keep), flush=True)
