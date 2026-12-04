# baselines_self_corr_pretrain_tinygsm

Spec: `setup.md`. Orchestration + report: `sweep.py` -> `RESULTS.md`.

## Question

Does self-correction fine-tuning beat the original loss (DUO: NELBO; S-FLM+trunc+ada: CE) on TinyGSM, measured by
GSM8K test accuracy?

## Runs (seed 1)

| run | init (HF `jdeschena/s-flm`) | loss |
|---|---|---|
| `m-duo_arm-ctrl` | `tinygsm/duo.ckpt` | NELBO |
| `m-duo_arm-sc` | same | NELBO, every sequence on the bridge toward argmax f_theta(z_start) |
| `m-sfm_arm-ctrl` | `tinygsm/sfm/sphere_dit_truncated_adaptive_no_renorm.ckpt` | CE, adaptive schedule |
| `m-sfm_arm-sc` | same | CE, self-correction bridge |
| `m-{duo,sfm}_arm-sc-g{0.9,0.5,0.1}` | same | as `sc`, gamma 0.9 / 0.5 / 0.1 (soft mixing, added 2026-11-18) |

All: `scripts/train/tinygsm/{duo,sfm_sphere_dit_truncated_adaptive_no_renorm}.sh` defaults, plus `FINETUNE_PATH`
(training.finetune_path: the checkpoint's EMA weights, fresh AdamW + data order), LR 1e-4 constant after 2.5k warmup,
30k steps, global batch 512, seq 512, bf16, EMA 0.9999. `sc`: SELF_CORRECTION True, target argmax, gamma 1.0, ramp
[0, 0]. The prompt (question) stays clean; only answer positions are noised / bridged.

Hypothesis: as on Sudoku for HBFM, bridging toward the model's own wrong answers trains it to repair them, so `sc`
gains GSM8K accuracy over `ctrl` at matched steps. Risk: the target is a one-shot argmax of every answer position
from pure noise (given the question), likely repetitive, off-distribution text rather than the sampler's own errors.

Soft mixing (2026-11-18): `sc` (gamma 1) collapsed for both methods (DUO 0 % by 10k; S-FLM +5.9 on e2 at 10k, then
2 % at 30k) while its `val/nll` on the data bridge rose, i.e. the model forgot the data bridge the sampler runs on.
`sc-g<gamma>` puts a share gamma of each micro-batch's sequences on the self-correction bridge and keeps the rest on
the data bridge (per-GPU 32: 29 / 16 / 3 rows for gamma 0.9 / 0.5 / 0.1). Question: is there a gamma that keeps
S-FLM's 10k gain through 30k and gives DUO any gain over `ctrl`? 0.9 / 0.5 are the Sudoku values (there 0.5 removed
DUO's seed collapse after the pretraining switch and 0.9 did not); 0.1 is the mostly-data end.

## Metric

GSM8K test (1319), 180 and 1024 sampling steps (1024 = the paper's TinyGSM setting, added 2026-11-20) and 4, 8, 16,
32, 64, 128 (added 2026-11-20: does self-correction reach an accuracy in fewer sampling steps?); results other than 180
in `eval/step<N>_e<i>_s<n>`; EMA weights, at steps 0 (= the init, shared), 10k, 20k, 30k:

- e1: S-FLM exact velocity over all words (top_k_v -1, greedy last step); DUO T 1.0, greedy noise removal.
- e2: S-FLM top-1 velocity; DUO T 1e-3, greedy noise removal.

## Compute (GCP project leave-one-out)

- Training: one 8 x A100 VM per run (80 GB: per-GPU 64; 40 GB: per-GPU 32 x 2 accumulation), 4 runs. Parent repo
  measured DUO at ~0.75-0.8 s/step on 40 GB x8 (`hbfm_tinygsm_512`), so ~6.5 h per run plus ~1/3 for the extra
  no-grad forward of `sc`. Spot / stockout restarts resume from `last.ckpt` (refreshed every 1000 steps).
- Fallback (2026-11-17 04:50Z, every 4/8-GPU pool stocked out for 3 h while 1-GPU VMs booted): each run also has a
  `--multinode 4` job (4 one-GPU A100 VMs, DDP over the VPC, per-GPU 64 on 80 GB, accumulation 2; est. ~1.4 s/step,
  ~12 h). Whichever of a run's two jobs starts first owns the run dir (`.owner`); the other exits on start. The global
  batch, LR and data are the same either way; only the all-reduce topology differs. Jobs 65-68 (submitted before the
  ownership check) are held, replaced by 74-77.
- Evals: one 1 x A100 VM each, 4 init + 24 checkpoint evals. S-FLM e1 samples in float64 over the whole vocabulary
  (A5000: ~12.5 GPU-h per checkpoint, hence A100 only). 1024-step evals (2026-11-20): 62 more (4 init + 58), est.
  ~1.2 h (DUO), ~1.7 h (S-FLM e2), ~2.7 h (S-FLM e1) each; the step checkpoints went back desa -> GCP through
  `gs://slurm-mlslurmhyp84824/bsct_tmp` (rsync over the IAP tunnel: 5 MB/s). Few-step evals (2026-11-20): one job per
  checkpoint and sampler runs the six step counts in turn (62 jobs, est. 0.4-0.8 h each).
- Storage: outputs on GCP `~/s-flm-bsc/outputs/<project>`; `sweep.py --migrate` (desa CPU job, every 15 min) copies
  them to `/share/desa/nfs02/sc3379/sfm_home/outputs/<project>` and deletes each GCP step checkpoint once its 16 evals
  are done and its desa copy matches by md5.
