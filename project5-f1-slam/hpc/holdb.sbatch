#!/bin/bash
#SBATCH -A cs_gy_6643-2026fa
#SBATCH -p c12m85-a100-1
#SBATCH --gpus-per-node=1
#SBATCH -t 06:00:00
#SBATCH -J p5hold
#SBATCH -o /scratch/cl8806/p5/holdb_%j.out
bash /scratch/$USER/p5/hold/holdb.sh
