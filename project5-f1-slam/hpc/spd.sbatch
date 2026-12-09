#!/bin/bash
#SBATCH -A cs_gy_6643-2026fa
#SBATCH -p n2c48m24
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -J p5spd
#SBATCH -o /scratch/cl8806/p5/spd_%j.out
export PATH=/scratch/$USER/p4/env/bin:$PATH; cd /scratch/$USER/p5/hc && cp ../hold/spdfix.py . && ASPEED=$(find ../k3 -name aspeed.pkl | head -1) python spdfix.py
