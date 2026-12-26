#!/bin/bash
# The tick job: `sweep.py --stage tick` every 10 min (pulls ch2263's results, submits the next jobs) until every cell
# has a result, then the report job. Submit from this folder (default_partition preempts its jobs: --requeue):
#   sbatch -J tinygsm_self_corr_finetune_tinygsm_memorization_tick -p default_partition --constraint=avx2 -c 1 \
#     --mem=4G -t 21-00:00:00 --requeue -o logs/tick_%j.log tick.sh
cd "$SLURM_SUBMIT_DIR"
export PATH=/usr/local/slurm/current/bin:/home/sc3379/anaconda3/envs/sfm/bin:$PATH
until python sweep.py --stage tick; do sleep 600; done
sbatch -J tinygsm_self_corr_finetune_tinygsm_memorization_report -p default_partition --constraint=avx2 -c 16 \
  --mem=48G -t 04:00:00 --requeue -o logs/report_%j.log --wrap "python report.py"
