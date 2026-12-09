#!/bin/bash
#SBATCH -A cs_gy_6643-2026fa
#SBATCH -p n2c48m24
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -J p5app
#SBATCH -o /scratch/cl8806/p5/app_%j.out
export PATH=/scratch/$USER/p4/env/bin:$PATH; W=/scratch/$USER/p5; cd $W/hc2 && cp ../hold/spdapply.py ../run/score.py . && ASPEED=$(find ../k3 -name aspeed.pkl | head -1) python spdapply.py $W/sp3/out.csv car.csv $W/pred/sp3_fix.csv && wc -l $W/pred/sp3_fix.csv
