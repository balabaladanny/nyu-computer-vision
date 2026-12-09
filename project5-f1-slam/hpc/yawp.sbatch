#!/bin/bash
#SBATCH -A cs_gy_6643-2026fa
#SBATCH -p c12m85-a100-1
#SBATCH --gpus-per-node=1
#SBATCH -t 02:00:00
#SBATCH -J p5yaw
#SBATCH -o /scratch/cl8806/p5/yaw/yaw_%j.out
W=/scratch/$USER/p5; export PATH=/scratch/$USER/p4/env/bin:$W/ff/bin:$PATH HF_HOME=$W/hf PYTHONPATH=$W/yaw/Pi3:$W/yaw/vggt
cd $W/run && nvidia-smi -L && date -u
for cfg in ${CFGS:-"pi3x 160 2" "pi3x 200 2" "vggt 160 2" "pi3x 160 1"}; do set -- $cfg
  MODEL=$1 ROWS=$2 STEP=$3 N=${N:-120} timeout 2400 python $W/yaw/yawp.py $W/yaw/p_$1_$2_$3.pkl 2>&1 | grep -v Warning | tail -12; date -u
done
