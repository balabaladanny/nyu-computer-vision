"""Remove a time offset per (track, car cluster) from an answer file with tshift.py (one call per group).
table.csv: track, car, ahead (seconds; + = the answer is ahead, rows move back).  Only known-track rows are touched.
python lagapply.py in.csv table.csv out.csv"""
import os, subprocess, sys, tempfile
import pandas as pd

src, tab, out = sys.argv[1:4]
p, car = pd.read_csv(src, index_col=0), pd.read_csv('data/ev/car_all.csv', index_col=0).car
cur, tmp = src, tempfile.mkdtemp()
for i, r in enumerate(pd.read_csv(tab).itertuples()):
    ids = p.index[(p.track == r.track) & (car.reindex(p.index) == r.car).to_numpy()]
    rows, nxt = f'{tmp}/rows{i}.csv', f'{tmp}/o{i}.csv'
    pd.DataFrame(dict(clip_id=ids)).to_csv(rows, index=False)
    msg = subprocess.run([sys.executable, 'tshift.py', cur, rows, str(r.ahead), nxt], env=dict(os.environ, SPEED='data/dl/frames_test.csv.gz', PYTHONPATH='.'),
                         capture_output=True, text=True)
    print(r.track, r.car, len(ids), msg.stdout.strip()[-90:], msg.stderr.strip()[-200:]); cur = nxt
q = pd.read_csv(cur, index_col=0); q.to_csv(out)
print('rows changed', int((q.fraction_start != p.fraction_start).sum()), 'of', len(p))
