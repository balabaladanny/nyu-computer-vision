"""Stage 5c (Kaggle GPU): odometry steps (metres, radians per 80 ms) of the test clips the head is unsure about
(the new tracks) -> a pickle {clip_id: [steps, 2]} for chain.py.
Run with the H and W of the model: python odo_test.py odo.pt out.pkl"""
import glob, os, sys
import pandas as pd, torch
from odo_cache import frames
from odo_train import Odo, prep, SCALE

find = lambda pat: glob.glob(f'/kaggle/input/**/{pat}', recursive=True)
pred = pd.read_csv(find('pred_val.csv')[0], index_col=0)
mp4 = {os.path.basename(f)[:-4]: f for f in find('validation_640/*.mp4')}
model = Odo().cuda().eval()
model.load_state_dict(torch.load(sys.argv[1]))
keep = {}
for i, cid in enumerate(pred.index[pred.conf < 0.8]):
    with torch.no_grad(), torch.autocast('cuda'):
        keep[cid] = (model(prep(frames(mp4[cid]).cuda())[None])[0].float() * SCALE).cpu().numpy().astype('f4')
    if i % 500 == 0:
        print(sys.argv[2], i, len(keep[cid]), flush=True)
pd.to_pickle(keep, sys.argv[2])
