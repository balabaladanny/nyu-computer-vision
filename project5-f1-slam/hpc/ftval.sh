# Test features with the trained backbone (ft.pt from the attached output of ftfull.sh)
exec < /dev/null
feat() { for g in 0 1; do CUDA_VISIBLE_DEVICES=$g PART=$g SPLIT=validation N=$1 timeout 6000 python featw.py > f$g.log 2>&1 & done; wait; tail -qn 2 f?.log; }
feat 20
ls feat_validation0.npy feat_validation1.npy || { tail -n 30 f?.log; exit 1; }
feat 0
