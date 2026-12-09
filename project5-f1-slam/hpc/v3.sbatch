#!/bin/bash
#SBATCH -A cs_gy_6643-2026fa
#SBATCH -p c12m85-a100-1
#SBATCH --gpus-per-node=1
#SBATCH -t 08:00:00
#SBATCH -J p5v3
#SBATCH -o /scratch/cl8806/p5/v3_%j.out
W=/scratch/$USER/p5; export PATH=/scratch/$USER/p4/env/bin:$W/ff/bin:$PATH HF_HOME=$W/hf TMPDIR=/tmp
cd $W/run && bash ../v3.sh
