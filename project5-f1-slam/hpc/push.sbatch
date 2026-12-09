#!/bin/bash
#SBATCH -A cs_gy_6643-2026fa
#SBATCH -p n2c48m24
#SBATCH -c 4
#SBATCH -t 02:00:00
#SBATCH -J p5push
#SBATCH -o /scratch/cl8806/p5/push_%j.out
bash /scratch/$USER/p5/push.sh
