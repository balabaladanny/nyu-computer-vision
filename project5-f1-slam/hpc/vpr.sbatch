#!/bin/bash
#SBATCH -A cs_gy_6643-2026fa
#SBATCH -p n2c48m24
#SBATCH -c 8
#SBATCH --mem=7G
#SBATCH -t 04:00:00
#SBATCH --array=0-23
#SBATCH -J p5vpr
#SBATCH -o /scratch/cl8806/p5/vpr/f_%a.out
W=/scratch/$USER/p5; export PATH=/scratch/$USER/p4/env/bin:$W/ff/bin:$PATH OMP_NUM_THREADS=8 NPART=24 HF_HOME=$W/hf TORCH_HOME=$W/hf/torch SET=held
cd $W/vpr && date -u && python -u vpr_feat.py $W/vpr/held 2>&1 | grep --line-buffered -v Warn; date -u
