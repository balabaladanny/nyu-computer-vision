#!/bin/bash
#SBATCH -A cs_gy_6643-2026fa
#SBATCH -p n2c48m24
#SBATCH -c 24
#SBATCH -t 03:00:00
#SBATCH -J p5tc
#SBATCH --array=0-19
#SBATCH -o /scratch/cl8806/p5/tc_%a.out
# Transcode the Hugging Face clips on 20 CPU nodes (Kaggle's file server cuts this cluster off after ~120 files):
# tasks 0-11 = twelfths of train.tar, 12-19 = eighths of validation.tar -> in/tc/{train,validation}_640/*.mp4
W=/scratch/$USER/p5; export PATH=$W/ff/bin:/scratch/$USER/p4/env/bin:$PATH; mkdir -p $W/in/tc; cd $W/in/tc; i=$SLURM_ARRAY_TASK_ID
if [ $i -lt 12 ]; then SPLIT=train SHARD=$i SHARDS=12 python -u $W/transcode.py; else SPLIT=validation SHARD=$((i - 12)) SHARDS=8 python -u $W/transcode.py; fi
