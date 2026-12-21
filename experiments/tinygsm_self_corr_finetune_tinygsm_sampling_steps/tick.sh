#!/bin/bash
# The tick job: sweep.py every 10 min (submits the cells whose checkpoints have been copied) until every cell has a
# result, then the figures (visualization/tinygsm_acc_vs_sampling_steps.py). Submit from this folder:
#   sbatch -J tinygsm_self_corr_finetune_tinygsm_sampling_steps_tick -p default_partition --constraint=avx2 -c 1 \
#     --mem=4G -t 3-00:00:00 -o logs/tick_%j.log tick.sh
cd "$SLURM_SUBMIT_DIR"
export PATH=/usr/local/slurm/current/bin:/home/sc3379/anaconda3/envs/sfm/bin:$PATH
until python sweep.py; do sleep 600; done
python ../../visualization/tinygsm_acc_vs_sampling_steps.py
