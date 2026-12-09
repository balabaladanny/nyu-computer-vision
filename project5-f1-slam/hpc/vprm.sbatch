#!/bin/bash
#SBATCH -A cs_gy_6643-2026fa
#SBATCH -p n2c48m24
#SBATCH -c 16
#SBATCH --mem=20G
#SBATCH -t 01:00:00
#SBATCH -J p5vprm
#SBATCH -o /scratch/cl8806/p5/vpr/m_%j.out
W=/scratch/$USER/p5; export PATH=/scratch/$USER/p4/env/bin:$PATH PYTHONPATH=$W/odo OMP_NUM_THREADS=16
cd $W/odo && python -u $W/vpr/vpr_match.py $W/c2base/feat_train $W/vpr/held_match.csv 2>&1 | grep --line-buffered -v Warn
