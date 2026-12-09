#!/bin/bash
#SBATCH -A cs_gy_6643-2026fa
#SBATCH -p n2c48m24
#SBATCH -c 4
#SBATCH --mem=12G
#SBATCH -t 01:00:00
#SBATCH -J p5lag
#SBATCH -o /scratch/cl8806/p5/odos/lag_%j.out
W=/scratch/$USER/p5; export PATH=/scratch/$USER/p4/env/bin:$PATH
cd $W/odo && python -u $W/odos/lagfit.py $W/odos $W/pred/f1_test.csv.gz $W/hc/fr_hc.csv $W/odos/lag.csv 2>&1 | grep -v Warn
