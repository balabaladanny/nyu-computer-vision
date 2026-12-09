#!/bin/bash
# Started by ~/.jupyter/jupyter_server_config.py on a GPU node (or by hand). One instance per Slurm job.
# queue_<kind>.txt: one "<backbone> <epochs> <suffix> <size>" per line, kind = a100 or other. Each line is claimed by exactly one node
# (mkdir is atomic), so two sessions never train the same model.
cd /scratch/$USER/p4
USER=${USER:-$(id -un)}; cd /scratch/$USER/p4
nvidia-smi >/dev/null 2>&1 || { echo "no GPU on $(hostname) at $(date), nothing to do"; exit 0; }
L=autorun_${SLURM_JOB_ID:-manual}.lock
mkdir $L 2>/dev/null || exit 0
G=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
case "$G" in *A100*|*V100*|*RTX*|*6000*) Q=queue_a100.txt;; *) Q=queue_other.txt;; esac
echo "autorun on $(hostname) job $SLURM_JOB_ID gpu $G queue $Q at $(date)"
while read -r bb ep suf size; do
  [ -z "$bb" ] && continue
  [ -e out/sub_ft_${bb}_con${suf}_f0.csv ] && { echo "skip $bb$suf (done)"; continue; }
  [ $SECONDS -gt ${P4_MAXSTART:-15000} ] && { echo "time budget of this job used up, not starting $bb$suf"; break; }
  mkdir claim_$bb$suf 2>/dev/null || { echo "skip $bb$suf (claimed by another node)"; continue; }
  echo "$SLURM_JOB_ID $(hostname) $G" > claim_$bb$suf/who
  echo "start $bb $ep $suf $size at $(date)"; bash run.sh $bb $ep $suf $size; echo "end $bb$suf at $(date)"
done < $Q
