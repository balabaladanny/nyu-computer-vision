#!/bin/bash
#SBATCH -A cs_gy_6643-2026fa
#SBATCH -p n2c48m24
#SBATCH -c 16
#SBATCH --mem=20G
#SBATCH -t 03:00:00
#SBATCH -J p5cars2
#SBATCH -o /scratch/cl8806/p5/cars2_%j.out
bash /scratch/$USER/p5/hold/cars2.sh
