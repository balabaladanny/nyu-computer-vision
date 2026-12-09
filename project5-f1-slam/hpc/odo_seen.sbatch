#!/bin/bash
#SBATCH -A cs_gy_6643-2026fa
#SBATCH -p n2c48m24
#SBATCH -c 8
#SBATCH --mem=7G
#SBATCH -t 02:00:00
#SBATCH --array=0-11
#SBATCH -J p5odos
#SBATCH -o /scratch/cl8806/p5/odos/o_%a.out
W=/scratch/$USER/p5; export PATH=/scratch/$USER/p4/env/bin:$W/ff/bin:$PATH OMP_NUM_THREADS=8 NPART=12
cd $W/odos && date -u && python -u odo_seen.py $W/odo/val/odo.pt $W/odos 2>&1 | grep -v Warn; date -u
