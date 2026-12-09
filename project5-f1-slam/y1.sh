# Last stage of the hand-in: sub/u1.csv (seen head + resmooth + new-track chain, from the HPC stages) -> the final file y1.csv.
# 1 reroute 40 low-confidence rows to their linked neighbours' track (= u2)   2 McLaren known-track rows: remove a -0.05 s
# time offset   3 place the rerouted rows from their neighbours (27 have sound speed)   4 put 2 and 3 into one file.
# Run from the project folder: bash y1.sh out_dir     (ends with a byte comparison against sub/y1.csv when that file exists)
set -e; O=${1:-out}; mkdir -p $O; export PYTHONPATH=.
python reroute.py sub/u1.csv data/links_validation.csv data/ev/moved40.csv $O/u2.csv
SPEED=data/dl/frames_test.csv.gz python tshift.py $O/u2.csv data/ev/mcl_rows.csv -0.05 $O/m3.csv
python nb.py $O/u2.csv data/odo_pred_test.pkl data/links_validation.csv data/dl/frames_test.csv.gz data/ev/moved40.csv $O/sp1.csv
python - $O <<'PY'
import sys, pandas as pd
u2, m3, sp1 = [pd.read_csv(f'{sys.argv[1]}/{n}.csv', index_col=0) for n in ('u2', 'm3', 'sp1')]
a, b = (m3 != u2).any(axis=1), (sp1 != u2).any(axis=1); assert not (a & b).any()
u2[a] = m3[a]; u2[b] = sp1[b]; u2.to_csv(f'{sys.argv[1]}/y1.csv'); print('y1 rows changed vs u2:', int(a.sum()), '+', int(b.sum()))
PY
[ -f sub/y1.csv ] && cmp $O/y1.csv sub/y1.csv && echo "SAME as sub/y1.csv"
