# Pilot: frozen vs fine-tuned image backbone, DINOv2 vs DINOv3 (ViT-B), on the same 2,500 train + 600 val_seen clips,
# each scored with the same GRU head (video only). GPU 0: DINOv2, GPU 1: DINOv3.
exec < /dev/null                                   # ffmpeg under `timeout` stops for good if it can read the terminal
export BIN=10
pip install -q -U timm 2>&1 | tail -1
one() {   # one <gpu> <name> <timm model>: features before and after training, then the head on both
  CUDA_VISIBLE_DEVICES=$1 MODEL=$3 timeout 9000 python -u ft.py $2 > $2.log 2>&1
  for d in $2_base $2_ft; do (cd $d && ln -sf ../data data && CUDA_VISIBLE_DEVICES=$1 ROOT=. timeout 1200 python ../loc_head.py > ../$d.log 2>&1); done
  grep "step .*000/\|DONE\|GRU" $2.log $2_base.log $2_ft.log
}
both() { (one 0 $1v2 vit_base_patch14_reg4_dinov2.lvd142m) & (one 1 $1v3 vit_base_patch16_dinov3.lvd1689m) & wait; }
N_TRAIN=80 N_SEEN=20 timeout 600 python ft.py cache | tail -1                    # short trial of the whole path
FT_EPOCHS=1 EPOCHS=5 both s > smoke.txt 2>&1
[ $(grep -c "GRU.*val_seen" smoke.txt) -ge 4 ] || { cat smoke.txt; tail -n 30 s*.log; exit 1; }
grep GRU smoke.txt; rm -rf sv2* sv3* smoke.txt
timeout 2400 python ft.py cache | tail -1
N_MODELS=2 both p
