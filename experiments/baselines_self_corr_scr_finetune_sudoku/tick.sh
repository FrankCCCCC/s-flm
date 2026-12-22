#!/bin/sh
# Every 10 minutes: resubmit the cells whose job vanished (preempted onto a node it cannot run on) and refresh
# RESULTS.md. Ends once no cell is left to submit and none is queued.
#
# Usage (a CPU job, from the repo root):
#   sbatch -p default_partition --constraint=avx2 -c 1 --mem=2G -t 3-00:00:00 --requeue -J scr_sudoku_tick \
#       -o experiments/baselines_self_corr_scr_finetune_sudoku/logs/tick_%j.log \
#       experiments/baselines_self_corr_scr_finetune_sudoku/tick.sh
export PATH=/share/desa/nfs02/sc3379/sfm_home/envs/sfm/bin:/usr/local/slurm/current/bin:$PATH
dir=experiments/baselines_self_corr_scr_finetune_sudoku
while true; do
  echo "[$(date)] tick"
  # a failed squeue / sbatch makes sweep.py exit non-zero: then this round decides nothing
  if check=$(python $dir/sweep.py --stage check) && scr=$(python $dir/sweep.py --stage scr); then
    echo "$check $scr" | grep -E "submitted|stage"
    python $dir/report.py
    if ! echo "$check $scr" | grep -q submitted && queue=$(squeue -h -u sc3379 -o %j) \
        && ! echo "$queue" | grep -q "^baselines_self_corr_scr_finetune_sudoku_"; then
      echo "[$(date)] DONE"
      exit
    fi
  fi
  sleep 600
done
