#!/bin/bash
#SBATCH -A cs_gy_6643-2026fa
#SBATCH -p c12m85-a100-1
#SBATCH --gpus-per-node=1
#SBATCH -t 10:00:00
#SBATCH -J p5ft
#SBATCH -o /scratch/cl8806/p5/gpu_%j.out
# plain batch job (no Jupyter in between: an idle GPU is shut down after 10-20 min)
cd /scratch/$USER/p5 && for s in train validation; do echo "$s: $(ls in/tc/${s}_640 | wc -l) clips"; done && bash gpu.sh
