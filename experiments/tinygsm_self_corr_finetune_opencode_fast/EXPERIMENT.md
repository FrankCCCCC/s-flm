# tinygsm_self_corr_finetune_opencode_fast

**Question** (setup.md). Starting from the TinyGSM release already fine-tuned on OpenCoder, how much does
self-correction fine-tuning (sc) improve pass@1 on HumanEval and on the 1,000 held-out OpenCoder problems over a plain
SFT continuation (ctrl), on all of OpenCoder and on the model's own pass@5 = 0 hard subset, over a short run (6k
steps)? How do the DUO evidence weights `sampler.last_step_evidence` (Evaluation 1) and
`sampler.posterior_decode_weight` (Evaluation 2) change the result?

**Hypothesis** (from ../tinygsm_self_corr_finetune_opencode/RESULTS.md, the 30k-step version on the hard subset only):
every run there was best at 5k-10k and fell after; at 5k-10k S-FLM sc beat ctrl by ~4-5 points (and held the init's
level), DUO sc beat ctrl only with an evidence weight 0.4-0.5 and began to collapse under the standard decode from 10k.
Expected here: the same ordering at 1k-6k, little or no DUO collapse before 6k, a smaller fall of ctrl on `all` than on
`hard`; gamma 1.0 collapses DUO sooner than gamma 0.9.

## Design

| | |
|---|---|
| methods | DUO, S-FLM (sphere-DiT, truncated adaptive schedule); user 2026-12-19: DUO and S-FLM only (MDLM / AR have no OpenCoder SFT checkpoint) |
| init (`INIT_CKPT` = `training.finetune_path`) | as ../tinygsm_self_corr_finetune_opencode: DUO `duo_seed1/.../ep677_step151875_val0.1047.ckpt`, S-FLM `sfm_seed1/.../ep454_step101250_val0.4174.ckpt` of `/share/desa/nfs02/sc3379/sfm_home/outputs/tinygsm_opencode_finetune/` |
| data | `all`: `data=opencoder data.heldout_size=1000`; `hard`: HF `FrankCCCCC/self_corr_data_cache` `tinygsm_pretrained/opencode_finetune/hard_k5/<m>` (DUO 35,225 rows, S-FLM 56,843) |
| arms | `ctrl`; `sc_g-<gamma>_t-<tau>`: `training.self_correction=True`, target argmax, ramp [0, 0], gamma {1.0, 0.9} x tau {0.5, 0.8, 1.0} |
| seeds | 1 only (user, 2026-12-19) |
| recipe | 6k steps, LR 1e-4 constant after a 500-step warmup, AdamW 0.9 / 0.999, wd 0, batch 512, seq 512, SmolLM-135M tokenizer, bf16, EMA 0.9999 continued from the init, a checkpoint every 1k steps |
| runs | 2 methods x 2 data x 7 arms = 28 |

Evaluation (256 sampling steps): pass@1 (`mode=code_eval`) on HumanEval (164) and the held-out OpenCoder problems
(1,000), EMA weights, at step 0 (the init) and 1k-6k:

| sampler | S-FLM | DUO |
|---|---|---|
| e1 | exact velocity, top_k_v = -1, greedy last step | T 1.0, greedy noise removal, `sampler.last_step_evidence` w |
| e2 | exact velocity, top_k_v = 1, greedy last step | T 1e-3, greedy noise removal, `sampler.posterior_decode_weight` w (`posterior_decode=True`; w 0 = False) |

w in {0, 0.4, 0.45, 0.5, 1.0}. Cells: DUO 14 runs x 6 checkpoints x 10 samplers x 2 tests = 1,680; S-FLM 336; plus
the inits (DUO's 20 cells are copied from ../tinygsm_self_corr_finetune_opencode, the same checkpoint and samplers).

## Code

`sweep.py` (orchestration only; the train / sample scripts are `scripts/{train,sample}/code/<m>.sh` unchanged, the sc
and checkpoint settings Hydra overrides). Outputs: `outputs/tinygsm_self_corr_finetune_opencode_fast/<run>/
{checkpoints, eval/c-<step>/<sampler>_<humaneval|heldout>/results.json}`.

## GPU allocation and wall clock

Sites (user 2026-12-19: desa and ch2263 on unicorn and G3; sc3379 has no G3 account):

- **desa** (kuleshov-compute-02, 10x A6000; kuleshov-compute-03, 10x A5000; its jobs preempt the `gpu` partition's
  scavenger jobs): all 28 trainings (2 GPUs; S-FLM on A6000s only, per-GPU batch 32 = accumulation 8 as in the 30k
  experiment, since S-FLM's adaptive schedule refits once per micro-batch; DUO also on A5000s at 16, accumulation 16);
  per checkpoint one 1-GPU eval job after the training: DUO's 20 cells (A6000 batch 16 / A5000 batch 8), S-FLM's e2
  cells (A6000).
- **ch2263**: S-FLM's e1 cells (float64 velocity over the vocabulary: ~10 h per held-out cell on an A6000), on
  nlplarge-compute-01's A100s (partition `nlplarge`; 3 GPUs are other users', 4 ch2263's own interactive sessions,
  which `nlplarge-claire-highpri` would preempt, so it is not used) or G3's g3-compute-17 B200 (QoS `claire`: one GPU
  for the whole group). A tick job copies each finished S-FLM checkpoint to ch2263's /home and submits its e1 job.

Measured (smoke test, below; 30k experiment): DUO training 2x A6000 4.4-5.8 s/step (~7.5-9.7 h per run), 2x A5000
~8.3 s/step (~14 h); S-FLM training 2x A6000 ~4.5 s/step (~7.5 h). DUO eval per checkpoint (20 cells): ~10.7 h on an
A6000 (held-out cell 42 min, 74 min with posterior decoding; HumanEval 7-12 min), ~13 h on an A5000. S-FLM e2 per
checkpoint ~45 min on an A6000.

Totals (GPU-hours): trainings ~520, DUO evals ~1,000, S-FLM e2 ~60 on desa (~80 h with all 20 GPUs); S-FLM e1 ~50 on
the A100 / B200. Expected end: ~Dec 23 if desa stays ours.

## Commands (from the repo root, sfm env, login node)

```bash
python experiments/tinygsm_self_corr_finetune_opencode_fast/sweep.py --stage sync    # code, caches, S-FLM init -> ch2263
python experiments/tinygsm_self_corr_finetune_opencode_fast/sweep.py --stage train   # trainings + desa eval jobs
python experiments/tinygsm_self_corr_finetune_opencode_fast/sweep.py --stage tick    # pull, S-FLM e1 jobs (the tick job loops it)
```

## Log

2026-12-19 ~19:30 (user /goal: "Read Agent.md and experiments/tinygsm_self_corr_finetune_opencode_fast/setup.md,
conduct experiments on desa and ch2263 both unicorn and g3. Only seed=1, DUO and S-FLM"): 28 runs. First plan (each
ch2263 site trains and evaluates its own S-FLM / DUO runs) dropped before any launch: the A100 node had one free GPU
(a 1-GPU job's start estimate: Dec 26) and G3's group QoS one B200, shared. DUO init cells copied from
../tinygsm_self_corr_finetune_opencode/m-duo_init (20 results).

Smoke test (2026-12-19 19:51; 4 steps, a checkpoint every 2, eval at 4 sampling steps; outputs `<NAME>_smoke`, session
scratchpad): desa 2x A5000 at per-GPU batch 16 (DUO hard sc g0.9 t1.0, accumulation 16): trains (1.9 micro-batches/s,
~8.3 s/step; 18.9 GB of 24), evaluates (e2 w 0.45). ch2263 A100 (S-FLM all sc g1.0 t1.0, batch 64): trains, its e1 /
e2 cells run at EBS 32 (22.5 GB). G3 (DUO): pending behind the group's one B200 (QOSGrpGRES).

2026-12-19 ~20:00 launched: `--stage train` (desa: 28 trainings 281408-281435, S-FLM first; 168 eval jobs, one per
run x checkpoint after its training; S-FLM init e2 HumanEval 281627 — its held-out e2 cell is the A6000 hardware
check of ../tinygsm_self_corr_finetune_opencode, copied). At launch kuleshov-compute-02 had 6 A6000s + ~900 GB of its
memory held by another user's three 1-day jobs (vc383), so S-FLM (A6000s only) trains one run at a time at first;
DUO fills the A5000s. Tick job 281692 (default_partition, totient-cpu-03): `--stage tick` every 20 min; first e1 job
= S-FLM init on the A100s (ch2263 281706). Submission log: `logs/submit_train_*.txt`.
2026-12-19 22:30: S-FLM init e1 on the A100 done (35 min; held-out 23.3, HumanEval 2.4; A5000 batch 8: 22.7 / 2.4);
a held-out e1 cell takes ~30 min on an A100 (55 s per batch of 32). The Slurm database went down ~21:30 (`squeue -M
g3` fails): `--stage tick` crashed on it; sweep.py now skips a ch2263 site whose squeue fails (DOWN). 6 trainings run
(5 DUO on the A5000s, S-FLM all ctrl on 2 A6000s; 1k checkpoints written).
2026-12-20 02:30: S-FLM all ctrl training done (281408, ~5.6 h, 6k checkpoints); its e2 eval jobs wait for an A6000
(kuleshov-compute-02: 8 GPUs = 4 S-FLM trainings, the other 2 another user's; S-FLM trainings precede evals). Its e1
cells 1k-5k done on the A100; S-FLM sc g1.0 t0.5 e1 c-1000 running. G3 still unreachable (Slurm DB down).
2026-12-20 04:30: DUO all ctrl training done (281422, ~8.1 h on 2 A5000s); DUO all sc g0.9 t0.8 took its GPUs. Evals
queue behind the remaining trainings (lower job ids first). 41 results; G3 / sacct still down (Slurm DB).
2026-12-20 06:30: DUO all sc g1.0 t{0.5, 0.8, 1.0} trainings done (~10 h each on 2 A5000s; 5 of 28 done, 9 running:
DUO hard ctrl / hard sc g1.0 t0.5 started). Two S-FLM e1 jobs now run at once on the A100 node. 47 results.
2026-12-20 08:30: S-FLM all sc g1.0 t0.5 / t0.8 trainings done (~7.8 h each on 2 A6000s; S-FLM sc is slower than ctrl's
5.6 h); DUO all sc g0.9 t0.5 done (~8.5 h). 8 of 28 done, 8 running. kuleshov-compute-02: another user holds 3 A6000s,
so 1 sits idle (the next S-FLM training needs 2; 1-GPU evals queue behind it). 63 results.
2026-12-20 10:30: Slurm DB back (sacct, `squeue -M g3`): no FAILED / CANCELLED job of this experiment. The tick now
submits to G3 too (S-FLM all sc g0.9 t0.5 e1 c-4000, 258910), pending behind the smoke job 257653 on QoS claire, whose
one GPU another group member's B300 job holds (~4.6 h of its run time left). S-FLM all sc g0.9 t0.5 training done;
10 of 28 done, 8 running. 76 results; 58 S-FLM checkpoints left for e1.
2026-12-20 12:30: all 20 desa GPUs ours (5 S-FLM + 5 DUO trainings); 10 of 28 trainings done; 90 results (S-FLM all
e1 through 6k for 5 arms). G3: smoke 257653 + e1 258910 wait on g3-compute-17 (Resources).
2026-12-20 13:20 (user: "Double check if you can access ch2263 gpus" -> "Ok, do it"): ch2263 has QoS claire (1 GPU
group-wide, priority 100) and g3 (priority 10, no group GPU cap, preempted and requeued by claire jobs) on G3; both
B200 nodes (g3-compute-17/18) were full, the A100 node too (2 ours, 4 ch2263's sessions, 2 others). `--stage tick` now
also sends DUO eval jobs to g3-compute-17 under QoS g3 (`tick_duo`: `<run>_g3eval_c-<k>`, 20 cells, B200 batch 32,
the checkpoint pushed to `{NAME}_ckpts`, at most 2 pending), taking ready checkpoints from the END of desa's eval queue
(highest desa job id first) while desa starts from the lowest; a desa eval job skips each cell whose results.json the
tick has pulled by the time it starts (so only cells at the meeting point can run twice). `pull` no longer overwrites
an existing results.json. DUO cells thus mix A5000 (batch 8), A6000 (16) and B200 (32) hardware; RESULTS will say
which cell ran where (results.json `checkpoint` path: `{NAME}_ckpts` = G3).
2026-12-20 14:30: DUO all sc g0.9 t0.8 training done (9 h 56 min); 11 of 28 done, 10 running. One of ch2263's
interactive sessions ended: 4 S-FLM e1 jobs now run on the A100s (44 checkpoints left). G3: QoS claire's GPU taken
again (QOSGrpGRES); the 2 DUO g3eval jobs wait (Priority). 105 results.
2026-12-20 16:30: done since 14:30: DUO hard ctrl (8 h 31 min), DUO all sc g0.9 t1.0, S-FLM all sc g0.9 t0.8, S-FLM
hard ctrl (6 checkpoints each; only the usual pymp tmpdir rmtree errors at exit); 15 of 28 done, 10 running, 3 pending
(S-FLM hard g0.9 t0.8 / t1.0, DUO hard g0.9 t1.0). nlplarge: other users now hold 5 A100s, 1 e1 job runs. G3 unchanged.
119 results.
2026-12-20 18:30: done since 16:30: DUO hard sc g1.0 t0.5 / t0.8, S-FLM all sc g0.9 t1.0 (all S-FLM all-data runs
trained); 18 of 28 done, 9 running, 1 pending (S-FLM hard g0.9 t1.0). The first desa DUO eval jobs started on the
freed A5000s (DUO all ctrl c-1000 / c-2000, 18:26). 4 e1 jobs on the A100s again. G3 unchanged. 135 results.
2026-12-20 20:30: done since 18:30: S-FLM hard sc g1.0 t0.5 / t0.8 (6 checkpoints each); 20 of 28 done, 8 running
(the last, S-FLM hard g0.9 t1.0, started 19:01). S-FLM e2 evals started on the freed A6000s: init (HumanEval cell,
1/164 vs 3/164 in ../tinygsm_self_corr_finetune_opencode; 245 / 233 held-out), all ctrl c-1000 / c-2000. nlplarge: 2
e1 jobs PREEMPTED (311953, 314487; cancelled, not requeued); the tick resubmits the missing cells (312417 done). 164
results.
2026-12-20 22:30: trainings unchanged (20 of 28 done, 8 running). S-FLM e2 all ctrl c-1000 / c-2000 done; their 2
A6000s went to DUO all ctrl c-3000 / c-4000 (desa takes the lowest job ids first). e1: 16 cells left, 4 on the A100s.
190 results.
2026-12-21 00:30: S-FLM hard sc g0.9 t0.5 training done (8 h 0 min, 6 checkpoints); 21 of 28 done, 7 running (DUO hard
g1.0 t1.0 in its last epoch at 10 h 24 min). DUO all ctrl evals c-1000..c-6000 all running (2 on A5000, 4 on A6000).
e1: 7 cells left, all waiting for checkpoints except all g0.9 t0.5 c-4000 (G3 258910, QoS claire, pending since Dec 20
10:30). 222 results.
2026-12-21 02:25: tick job 281692 PREEMPTED (cancelled, not requeued) on default_partition at 01:55; resubmitted the
same loop with --requeue as 325303 (garg-cpu-01), first pass OK. Done since 00:30: S-FLM hard sc g1.0 t1.0, g0.9 t0.8;
DUO hard sc g1.0 t1.0, g0.9 t0.5, g0.9 t0.8 (6 checkpoints each); 26 of 28 done, 2 running (S-FLM hard g0.9 t1.0, DUO
hard g0.9 t1.0). e1: 3 cells left. Desa DUO evals on every freed GPU.
2026-12-21 03:06: all 28 trainings done (DUO hard g0.9 t1.0 02:55, S-FLM hard g0.9 t1.0 ~03:00; each has the 6 step
checkpoints and reached max_steps=6000; no failures). Every desa GPU (10 A6000 + 10 A5000) now runs eval jobs. e1: 3
cells left. 311 results.
2026-12-21 04:40: G3 smoke 257653 (02:40, 4 min) and S-FLM all g0.9 t0.5 e1 c-4000 258910 (02:45, 17 min) ran on the
B200 (g3-compute-17, QoS claire): every S-FLM e1 cell is in (the tick's e1 count is 0). Smoke: DUO e1 / e2 cells on G3
written, so G3 runs DUO. Smoke leftovers deleted (ch2263: DUO init copy, opencode hard subsets, OpenCoder training
cache, the _smoke outputs + logs, all created Dec 19 19:49 by --stage sync; desa: the _smoke logs, scratchpad smoke
outputs). Kept on ch2263: the S-FLM init copy and the 2 eval caches (G3 DUO evals read them). 364 results
(180 DUO).
- 2026-12-21 06:30 EST: no failures since 04:40. 441 results (258 DUO, 184 S-FLM incl. init). 20 desa eval jobs
  run (DUO all: ctrl, sc g1.0 t0.5 / t0.8 / t1.0); G3 g3eval 259304 / 259305 still pending (Priority).
- 2026-12-21 08:30 EST: no failures. DUO all ctrl c-1000 / c-2000 done (12 h each on A5000); 498 results (314 DUO).
  G3 259304 / 259305 still pending (Priority).
- 2026-12-21 10:30 EST: no failures (watcher 03:06-09:06 clean, restarted). DUO all ctrl c-3000 / c-4000 done;
  560 results (376 DUO); 80 DUO checkpoints left (~40 h on 20 GPUs), then the short S-FLM e2 jobs. G3 still pending.
- 2026-12-21 12:30 EST: no failures. DUO all ctrl complete (6 ckpts); all sc g0.9 t0.5 started; 623 results (439 DUO);
  74 DUO checkpoints left. G3 259304 / 259305 still pending (Priority).
- 2026-12-21 14:30 EST: no failures. 694 results (508 DUO); 70 DUO checkpoints left. G3 259304 / 259305 still pending.
- 2026-12-21 15:20 EST: user asked to use more GPUs. ch2263 nlplarge: all 8 A100s allocated (2 ch2263's interactive
  230925, 6 others) and the node is draining; G3: 151 / 152 GPUs busy, 259304 est. start Dec 22 11:10 (QoS g3), B300s
  equally full. User chose (option "A5000/A6000 only"): the 50 pending DUO eval jobs updated with `scontrol update
  Partition=desa,gpu Features="a5000|a6000" ExcNodeList=desa-compute-01,yu-compute-01,ellis-compute-02,dgx2-compute-0[1-4]
  Requeue=1` (same GPU models as kc-03 / kc-02, so eval batch 8 / 16 as before). First ones on sun-compute-01 (A6000),
  ju-compute-01 (A5000), marschner-compute-03 (A6000); one preempted on davis-compute-02 and requeued (Restarts=1).
  sweep.py unchanged (a DUO eval job resubmitted by --stage train goes to desa only).
- 2026-12-21 16:30 EST: 43 eval GPUs busy (20 desa + 23 `gpu`: A5000 brandal / davis-02 / ju-01, A6000 klara / sun-01 /
  sun-03 / marschner-03 / lil-04 / nikola-15 / portal-01; all sampling, 1 preemption requeued). 802 results (604 DUO),
  64 DUO ckpts with cells to do. G3 259304 / 259305 (hard sc g1.0 t0.8 c-3000 / c-2000) now duplicate 281512 / 281509,
  which run on `gpu` -> asked the user whether to cancel them.
- 2026-12-21 18:30 EST: 57 eval GPUs busy (20 desa + 37 `gpu`); every DUO checkpoint left is running or pending
  (55 running, 9 pending); 1008 results (799 DUO). The 64 pending S-FLM e2 jobs got the same scontrol update with
  Features=a6000 (S-FLM e2 stays on A6000, as kc-02) + ExcNodeList adds kuleshov-compute-03. ch2263's interactive
  230925 ended; nlplarge-compute-01 still draining (6 A100s other users). G3 259304 / 259305 still pending.
- 2026-12-21 20:25 EST: 1267 results (993 DUO, 274 S-FLM); 74 eval jobs running (57 DUO, 17 S-FLM), 36 pending; no failures. G3 jobs 259304 / 259305 (duplicates of desa 281512 / 281509, running on `gpu`) cancelled with the user's yes; the tick may submit up to 2 new G3 DUO jobs for still-pending desa checkpoints (by design). User: S-FLM e2 on desa or `gpu` A6000 both fine, finish asap; every desa / `gpu` A5000 + A6000 busy, G3 B200s 16/16 busy, so nothing idle to add.
- 2026-12-21 20:30 EST: 1281 results (1007 DUO, 274 S-FLM); tick submitted G3 264769 (DUO hard sc g0.9 t0.8 c-6000) / 264770 (hard sc g1.0 t1.0 c-2000), both pending at Priority; no failures.
- 2026-12-21 22:30 EST: S-FLM COMPLETE (340 / 340 incl. init). DUO 1221 / 1700, 55 eval jobs running (16 desa, 39 `gpu`), none pending, every unfinished checkpoint has a job; no failures. G3 264769 / 264770 still pending; their desa twins 281534 / 281518 started 21:12 / 21:42 on `gpu` / desa, so the G3 jobs are duplicates again (not cancelled: needs the user's yes).
- 2026-12-22 00:30 EST: DUO 1393 / 1700; 54 eval jobs running (18 desa, 36 `gpu`), none pending; no failures; G3 264769 / 264770 still pending.
- 2026-12-22 02:30 EST: DUO 1524 / 1700; 52 eval jobs running (20 desa, 32 `gpu`), none pending; no failures; G3 264769 / 264770 still pending.
- 2026-12-22 04:30 EST: DUO 1636 / 1700; 30 eval jobs running (12 desa, 18 `gpu`), none pending; no failures; G3 264769 / 264770 still pending.
- 2026-12-22 06:30 EST: DUO 1684 / 1700; 9 eval jobs running (1 desa, 8 `gpu`), none pending; no failures; G3 264769 / 264770 still pending.
- 2026-12-22 08:30 EST: DUO 1694 / 1700; 2 eval jobs running (281518 desa, 281499 `gpu`); no failures; G3 264769 / 264770 still pending.
- 2026-12-22 10:30 EST: DUO 1697 / 1700; 281518 done; 281499 (hard sc g1.0 t0.5 c-1000, the last 3 cells) was preempted on `gpu`, restarted 08:33 on desa kuleshov-compute-03; no failures; report.py written. G3 264769 / 264770 still pending.
- 2026-12-22 13:35 EST: COMPLETE, 2040 / 2040 results (1700 DUO, 340 S-FLM incl. init); no failed jobs. report.py + RESULTS.md written. G3 264769 / 264770 never started and are redundant (not cancelled: needs the user's yes).
