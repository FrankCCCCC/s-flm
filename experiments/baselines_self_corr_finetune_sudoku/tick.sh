#!/bin/sh
# RePlaid + Psi-sampler pipeline (user 2026-12-19), in dependency order: every 10 minutes rerun the stages of both
# sweeps. Each stage is idempotent and skips the cells whose checkpoints do not exist yet, so this starts the next
# stage when its inputs are written and resubmits a job that vanished (preempted onto a node it cannot run on).
# Ends, after both reports, once no stage has a job to submit and none is queued.
#
# Usage (a CPU job, from the repo root):
#   sbatch -p default_partition -c 1 --mem=2G -t 2-00:00:00 -J plaid_psi_tick -o experiments/baselines_self_corr_finetune_sudoku/logs/tick_%j.log \
#       experiments/baselines_self_corr_finetune_sudoku/tick.sh
export PATH=/share/desa/nfs02/sc3379/sfm_home/envs/sfm/bin:/usr/local/slurm/current/bin:$PATH
pre=experiments/baselines_self_corr_pretrain_sudoku ft=experiments/baselines_self_corr_finetune_sudoku
while true; do
  echo "[$(date)] tick"
  out=$(python $pre/sweep.py --stage ctrl --only replaid; python $pre/sweep.py --stage few --only replaid
        python $ft/sweep.py --stage 1 --only replaid; python $ft/sweep.py --stage gamma --only replaid
        python $ft/sweep.py --stage few --only replaid; python $ft/sweep.py --stage psi)
  echo "$out" | grep -E "submitted|^stage"
  if ! echo "$out" | grep -q submitted && ! squeue -h -u sc3379 -o %j | grep -q "^baselines_self_corr_.*_sudoku_"; then
    python $pre/report.py > /dev/null && python $ft/report.py > /dev/null && echo "[$(date)] DONE"
    exit
  fi
  sleep 600
done
