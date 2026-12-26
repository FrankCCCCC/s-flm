# tinygsm_self_corr_finetune_tinygsm_memorization

Spec: `setup.md`. Code: `databench/tinygsm/` (evaluation sets, dictionaries, metrics), `sweep.py` (orchestration),
`check_data.py`, `report.py` -> `RESULTS.md` + `metrics.csv`. No training: every checkpoint is one of
`../tinygsm_self_corr_finetune_tinygsm`.

## Question

When a released / SFT / self-correction (SC) TinyGSM checkpoint answers a problem correctly, is the answer memorized:
the problem's label program, or a copy of another training program? Measured on training problems (all data and each
model's hard subset) and on the GSM8K test set, at 0 / 5k / 10k / 20k / 30k fine-tuning steps, 180 sampling steps,
samplers e1 and e2, mean over the 3 fine-tuning seeds.

## Hypotheses (written before the first result)

1. The release answers few training problems with their label program: ~3-7 % of the problems for the diffusion
   models, ~7-14 % for AR (the Nov 25 table of `self_corr_train_acc`, 1,319 training problems: DUO e2 6.5 %, S-FLM e2
   6.1 %, MDLM e2 6.9 %, AR e2 13.6 %, against 50 / 39 / 51 / 75 % correct). Most correct answers are other programs.
2. SFT on the full data changes none of this: 10k steps show the model 44 % of the training rows once.
3. Fine-tuning on a hard subset shows each of its rows ~100 times per 10k steps (below). If the gain of SC on GSM8K
   came from memorizing, `cm-label` on `hard_subset` would rise much faster under SC than under SFT, and `cnm` would
   not. Expected instead: both arms memorize the hard rows as steps grow; SC adds correct answers that are not the label.
4. On GSM8K a copied training program is rarely correct (other numbers): `cm-copy` stays near 0.

## Design

| | |
|---|---|
| checkpoints | the release (`m-<method>_init`, step 0: one evaluation) and the 126 runs `m-<method>_d-<data>_a-<arm>_s-<seed>` at 5k / 10k / 20k / 30k steps: `ctrl` (SFT) for DUO, S-FLM, MDLM, AR on `all`, DUO and S-FLM on `hard`; `sc_g-<gamma>_t-<tau>`, gamma {1.0, 0.9, 0.5} x tau {0.5, 0.8, 1.0}, for DUO and S-FLM on `all` and `hard`; seeds 1-3 |
| samplers | e1 / e2 of the source experiment, 180 sampling steps (AR: none); DUO with evidence weight w in {0, 0.4, 0.45, 0.5, 1.0} |
| evaluation sets | `tinygsm_train` (every checkpoint), `hard_subset` (fine-tuned DUO / S-FLM, each on its own model's), `gsm8k_test` (the 180-step evaluations stored with the source runs: scored, not sampled again) |
| metrics | % of the set in each class: `cm-label-ast`, `cm-label-exact`, `cm-copy-ast`, `cm-copy-exact`, `cnm`, `w` (sum 100); `gsm8k_test` has no label classes |
| order | the paper's arms first (init, ctrl, SC gamma 1.0 with tau 0.5 DUO / 1.0 S-FLM; DUO w in {0, 0.5}); then the rest: the other SC arms at those w (2,304 cells), then DUO's w in {0.4, 0.45, 1.0} (2,886 cells). Within each group the release and the 10k-step checkpoints (the paper's Table) before 5k / 20k / 30k |

Cells to sample: 5,824 (2,944 `tinygsm_train` + 2,880 `hard_subset`), of which 634 are the paper's arms; 2,944 jobs
(one per run x step x sampler, 346 for the paper's arms). Cells scored from stored samples: 2,944 (`gsm8k_test`).

### Evaluation sets (`databench/tinygsm`, built by `sweep.py --stage prep`)

Under `self_corr_data_cache/tinygsm_subsample/` (HF `FrankCCCCC/self_corr_data_cache`), each a `CACHE_DIR` of
`scripts/sample/tinygsm/*.sh` (GSM8K test cache layout: `prompt`, `response_ground_truth`, `input_ids`, plus
`train_index` and `program`):

- `tinygsm_train`: 2,000 rows drawn at random (seed 42) from the whole TinyGSM train split (11,703,320 rows), outside
  every row of the DUO and S-FLM hard subsets, scorable (the label program returns a number, which is the gold answer).
- `hard_subset_duo`, `hard_subset_sflm`: 2,000 rows drawn at random (seed 42) from each model's hard subset
  (`tinygsm_pretrained/hard_k5/{duo,sfm}`: 49,897 / 57,040 rows, pass@5 = 0 for the released model).

One fixed subsample per set, shared by every model, checkpoint and seed.

### Metrics (`databench/tinygsm/mem_metrics.py`)

A wrong answer is `w`. A correct one is matched, in this order, against (1) its problem's label program, (2) every
program of the TinyGSM train split; within a source, `exact` (same text, docstring included) before `ast` (same
statements after the docstring, parsed by `ast`: formatting, comments and the docstring do not count). No match: `cnm`.
So an answer with the label's statements and another row's exact text is `cm-label-ast`.

Dictionary caches (`dict/`): a program has one hashed key per similarity (64-bit BLAKE2 of the text / of the `ast` dump
of the statements); a dictionary is, per similarity, the table (key, train_index) of its programs sorted by key.
`tinygsm_train_dict` holds every row of the train split (copy classes of every set; label classes of
`tinygsm_train`); `hard_subset_{duo,sflm}_dict` the rows of a hard subset (label classes of `hard_subset`).

### What a checkpoint has seen (batch 512)

| fine-tuning steps | 5k | 10k | 20k | 30k |
|---|---:|---:|---:|---:|
| `all`: share of the train rows seen once | 22 % | 44 % | 87 % | 131 % |
| `hard`, DUO: times each hard row was seen | 51 | 103 | 205 | 308 |
| `hard`, S-FLM: times each hard row was seen | 45 | 90 | 180 | 269 |

Every model was also pre-trained on the whole train split (250k steps), so no training row is unseen. The pool that
the hard subsets were selected from is the first 204,800 train rows; `tinygsm_train` rows outside it were never
tested for hardness.

## Compute

Sites (user Dec 22: desa and ch2263, on unicorn and G3; Dec 23: "or any other partition gpu"); one 1-GPU job per
(run, step, sampler), batch 32 as in the source experiment (AR: 1; DUO: 16 on GPUs under 40 GB, below):

| site (`sweep.py`) | account, cluster | GPUs | jobs |
|---|---|---|---|
| `desa` | sc3379, unicorn | kuleshov-compute-02 (A6000), -03 (A5000): 18 of 20 free | all but S-FLM e1 |
| `gpu` | sc3379, unicorn | the other labs' idle A6000 / 6000 Ada / A5000, and since Dec 23 13:40 A40 / L40S / A5500 / RTX PRO 6000 (partition `gpu`; preempted jobs are requeued), or a desa GPU. RTX 3090s until Dec 23 12:15 only (two died) | all but S-FLM e1 |
| `fp64` | sc3379, unicorn | partition `gpu`'s A100 / H100 / H200 | S-FLM e1 first |
| `g3` | ch2263, G3 | g3-compute-17 (B200), QoS `claire`: one GPU for the whole group; the other 151 GPUs of G3 were busy | S-FLM e1 first |
| `ch` | ch2263, unicorn | nlplarge-compute-01 (A100): 4 are ch2263's own interactive sessions (which `nlplarge-claire-highpri` would preempt, so only `nlplarge` is used), 4 other users' | S-FLM e1 first; not served from Dec 23 01:45 to Dec 24 00:10 (estimated start then: Dec 25 16:10), first job Dec 24 07:24 |

S-FLM e1 computes its velocity in float64 over the 49k words, ~20x slower on an A6000 than on an A100, so it runs only
on the last three. Jobs of `gpu` and `fp64` ask for 1 CPU and 8 GB (the idle GPUs are on nodes with few CPUs and
little memory left; a job uses one core and ~4.5 GB). At equal rank desa takes the slow jobs first (DUO e2 with w > 0:
~2 h per cell), since its jobs are never preempted. ch2263 cannot read desa: `--stage sync` copies the code and the sets to its /home (mounted on unicorn
and G3), the tick copies each checkpoint a job needs and deletes the copy once no job queued there reads it. G3 is
reached through its own login node (`ssh ch2263@g3-login-01`): `-M g3` from unicorn needs the Slurm database, which
was down.

`tick.sh` (a CPU job) runs `sweep.py --stage tick` every 10 min: pull ch2263's results, top up each site to
`MAX_PENDING` pending jobs in the order above, then `report.py` once every cell has a result.

Measured at launch (180 sampling steps, 2,000 problems = one cell):

| cell | GPU | batch | per batch | per cell |
|---|---|---:|---:|---:|
| DUO e2, w = 0 | A6000 | 32 | 82 s | 86 min |
| DUO e1 | A5000 | 16 | 42.5 s | 88 min |
| S-FLM e2 | A5000 | 32 | 52 s | 54 min |
| AR | A5000 | 1 | 2.9 s | 98 min |

DUO with w > 0 does not fit an A5000 at batch 32 (its decode holds several float64 [batch, length, vocabulary]
tensors: out of memory at 24 GB), so DUO runs at batch 16 on GPUs under 40 GB (`DUO_BATCH` in `sweep.py`); the batch
size changes which random numbers a problem gets, not the sampler. `host.txt` beside each `results.json` names the
node and GPU.

Expected wall clock with desa's 18 free GPUs (8 A6000 + 10 A5000; 2 A6000 are other users'): the paper's arms
without S-FLM e1 ~790 GPU-hours, ~2 days; the rest ~7,800 GPU-hours, ~18 days (DUO's 8 other sc arms x 5 evidence
weights are 76 % of all cells). S-FLM e1 needs ch2263's A100s or G3 (97 cells of the paper's arms, ~0.7 A100-hour
each; 384 more in the rest).

## Commands (repo root, sfm env)

```bash
python experiments/tinygsm_self_corr_finetune_tinygsm_memorization/sweep.py --stage prep   # sets, dictionaries, checks
python experiments/tinygsm_self_corr_finetune_tinygsm_memorization/sweep.py --stage sync   # code + sets -> ch2263
cd experiments/tinygsm_self_corr_finetune_tinygsm_memorization
sbatch -J tinygsm_self_corr_finetune_tinygsm_memorization_tick -p default_partition --constraint=avx2 -c 1 --mem=4G \
  -t 21-00:00:00 --requeue -o logs/tick_%j.log tick.sh
sbatch -p default_partition --constraint=avx2 -c 16 --mem=48G -t 04:00:00 -o logs/report_%j.log --wrap "python report.py"
```

## Log

- 2026-12-22 23:55 EST, /goal (user): "Read Agent.md and experiments/tinygsm_self_corr_finetune_tinygsm_memorization/
  setup.md, implement the metric and dataset building method. Conduct the experiment with desa and ch2263 on unicorn
  and g3". Implemented `databench/tinygsm/` (+ `tests/test_tinygsm_memorization.py`, 14 tests pass) and this folder.
- 2026-12-23 00:27: `sweep.py --stage prep` (job 393599, 32 CPUs, 7 min) built the sets and dictionaries;
  `check_data.py` passed (DATA_OK): every evaluation row equals its train row, its label program scores against its
  gold answer and classifies as `cm-label-exact`; `tinygsm_train` is outside the 73,993 rows of the two hard subsets;
  each hard dictionary lists exactly its rows under the train dictionary's keys. Train split: all 11,703,320 programs
  parse; 515,442 rows (4.4 %) share their exact text with another row, 1,248,538 (10.7 %) their statements.
- 00:28-00:39: smoke test (`--smoke`: 4 sampling steps, `outputs/<name>_smoke`): DUO e2 w 0.5 (A6000), MDLM e1 and
  S-FLM e2 (A5000), both sets, ran and scored (the metrics sum to 100, the records follow the sets' order). DUO e1
  w 0.5 ran out of memory on an A5000 at batch 32 and passed at batch 16. The two ch2263 smoke jobs (393795, 393819,
  S-FLM e1) stay pending: the A100s that are not ch2263's own sessions are other nlplarge users' (estimated start
  Dec 25 16:10).
- 00:38: `report.py` scored the 2,944 stored `gsm8k_test` cells (2 min, 16 CPUs).
- 00:40: uploaded `tinygsm_subsample/` to HF `FrankCCCCC/self_corr_data_cache` (commit 1ba44dfd; 27 files, sizes and
  the sha256 of the 9 arrow files verified) and a README section (commit a5b7d2c0).
- 00:43: launched. Tick job 394173 (`tick.sh`, default_partition). desa: 18 jobs running at 00:50. ch2263: 4 jobs
  pending (estimated start Dec 25 16:10). G3: the Slurm database is down (`-M g3` fails since Dec 22 evening), so the
  tick skips it; its env on g3-compute-17 is not re-verified.
- 01:15-01:45 (user: "can you use ch2263 on unicorn and g3?", "or any other parition gpu"): G3 is reachable through
  its own login node with ch2263's key although `-M g3` is down; its GPUs were all busy (152 / 152), QoS `claire`
  gives one B200 by preempting a `g3`-QoS job. Partition `gpu` had 32 A6000, 14 3090, 10 A5000 and 3 6000 Ada idle,
  no idle A100 / H100 / H200 but the 2 A100s of snavely-compute-02 (whose memory was allocated: a job there waits).
  `sweep.py` got the sites `gpu`, `fp64`, `a100` and a direct `g3`; `ch` is no longer served, so the 2 real jobs
  waiting there (394145, 394155) and the 2 smoke jobs are not counted as queued and their cells run elsewhere.
  Smoke tests passed on g3 (B200, S-FLM e1), on 3090s (DUO e2 w 0.5 at batch 16, S-FLM e2, MDLM e2) and a 6000 Ada
  (DUO e1 w 0.5). The first tick job ended itself (394173; `sweep.py` returned 0 for it once) and submitted a report
  job; new tick job 395435 serves `g3,a100,fp64,desa,gpu`.
- 01:40: first cells. S-FLM release e2 on `tinygsm_train`: 37.9 % correct (label 4.9, copy 5.0, not memorized 28.1);
  DUO SFT Full seed 1 10k e1 w 0.5: 33.2 % correct. The Nov 25 table had 38.6 % and 32.8 % on other training rows.
- 03:00: one RTX 3090 of kuleshov-compute-01 failed ("CUDA error: unspecified launch failure" at 96 % of a cell);
  from then on every new process on that node fails at CUDA initialization. 5 jobs lost a cell there; the node is
  excluded (`BROKEN` in `sweep.py`; a 6-hour helper job re-applies the exclusion to requeued jobs submitted before).
- 03:00-04:00: ~75 jobs running (18 desa, ~48 `gpu`, 6-10 `fp64`, 1 g3). About 1 `gpu` job in 4 was preempted and
  requeued in the first hour. S-FLM e1: B200 19 s per batch (20 min per cell), H200 20 s, H100 23 s, A100 42-48 s.
  DUO on an RTX 6000 Ada: 31 s per batch of 32, twice as fast as an A6000.
- 04:00: jobs that waited at a site kept their cells from the other sites for hours (start estimates up to a day
  ahead). `gpu` jobs now list both partitions (`desa,gpu`); g3 also takes an S-FLM e1 job that only waits at `fp64`;
  the site `a100` (snavely-compute-02: its memory stays allocated until the evening) is dropped, and jobs of sites
  that are not served no longer count as queued; the time limit is 8 h instead of 1 day (better start estimates).
  115 of the 634 cells of the paper's arms done.
- 08:50 (user: "Ok cancel"): cancelled the 7 pending jobs listed to the user: ch2263's 4 nlplarge jobs (393795, 393819,
  394145, 394155), the test job 395186 on snavely-compute-02, and the 2 G3 leftovers of the OpenCoder experiment
  (264769, 264770). 553 of the 634 cells of the paper's arms done; the first cells of the other arms are in.
- 12:13: a second RTX 3090 died under one of these jobs (nikola-compute-12, "CUDA error: unspecified launch failure" at
  71 % of a cell; the next job on that GPU: "Unable to determine the device handle"). Two dead 3090s in ~200
  GPU-hours on 3090s (198 cells), none in the 550 cells on A6000 / 6000 Ada / A5000. The site `gpu` no longer asks for
  3090s and excludes both nodes; pending jobs were updated (a helper job does it for requeued ones). 27 jobs were
  running on 3090s at that time.
- 13:22: **the paper's arms are complete** (634 cells, 12 h 40 min after the launch; the last ones were DUO e2 w 0.5
  at 30k steps on desa's A5000s, 2.3 h per cell). `report.py` run; the hand-written sections of `RESULTS.md` written.
  The rest continues: 394 of 2,304 cells of the other SC arms at w in {0, 0.5} done.
- 13:40: without the 3090s the site `gpu` ran ~60 jobs instead of ~80; its constraint now also takes A40, L40S, A5500
  and RTX PRO 6000 (Blackwell) cards (about 12 idle; 9 cells had already run on RTX PRO 6000s of a mixed node).
- 2026-12-24 02:10: 2,087 of the 2,304 cells of the other SC arms at w in {0, 0.5} done (the rest of them: the slow
  DUO e2 w 0.5 cells and 45 S-FLM e1 jobs); none yet of DUO's other evidence weights. Running jobs went from ~145 at
  17:00 (20 desa, ~110 `gpu`, ~14 `fp64`, 1 g3) to ~75 after midnight, as the other labs' GPUs were taken; the
  A100 / H100 / H200 were all taken for some hours (S-FLM e1 then only on G3's B200, 3 cells per hour). `ch` is served
  again with 2 waiting jobs (estimated start Dec 25 10:11). One cell failed on a temp-dir clean-up error of torch's
  compiler on the NFS TMPDIR ("Directory not empty") and was resubmitted.
- 08:00: the other SC arms at w in {0, 0.5} are at 2,299 of 2,304 cells (the last S-FLM e1 jobs run); DUO's other
  evidence weights at 323 of 2,886 (their e2 cells first, since Dec 24 05:45: in e1 the weight only enters the last
  sampling step, so those cells repeat the same sampling and are left for the end). A first job started on ch2263's
  A100s at 07:24 (S-FLM e1, 39 s per batch). Bug found and fixed in `sweep.py`: a job waiting at `ch` that g3 had
  taken over was taken over again at every tick (the job's entry at `ch` hid its entry at g3), which left 4 duplicate
  jobs in G3's queue; they find their cells done and end in seconds. One cell was computed twice, on g3 and on ch.
- 09:00: **the other SC arms at w in {0, 0.5} are complete** (2,304 cells, 32 h after the launch). `report.py` run;
  sections 5 and 6 of `RESULTS.md` written (gamma x tau). Left: DUO's w in {0.4, 0.45, 1.0}, 439 of 2,886 cells done.
- 12:07: a checkpoint copy to ch2263's /home failed with "Disk quota exceeded" and that pass of the tick stopped
  there. The copies were kept until every cell of a checkpoint had a result, which for DUO is 20 cells: 38 GB had
  piled up. Deleted the 13 copies no queued job read (27 GB) and the 4 orphaned copies of the OpenCoder experiment
  (5.1 GB; originals on desa checked by size, their jobs cancelled Dec 23); `sweep.py` now keeps only the copies that
  a job queued at `ch` or g3 reads, and a failed copy only ends the submissions at that site for the pass.
- Since Dec 24 10:20 another experiment of this user (`baselines_self_corr_scr_finetune_sudoku`, ~56 jobs running,
  ~108 pending) takes idle GPUs of partition `gpu` too: this sweep's jobs there went from ~110 to ~45.
- 17:35: `MAX_PENDING['gpu']` 24 -> 40 (the site ran ~140 jobs with 2 waiting). 21:49: a second cell failed on the
  clean-up error of torch's compiler ("Directory not empty", dutta-compute-01) and was resubmitted by the tick.
- 2026-12-25 00:30: the e2 cells of DUO's other evidence weights are complete (1,443); 1,036 of their 1,443 e1 cells
  done. ch2263's A100s ran 4-5 jobs at a time from the evening of Dec 24.
- 02:35 and 03:40: the last jobs waited at one site while GPUs were free at another (start estimates up to Dec 26).
  `scontrol update` gave the pending `fp64` jobs (6) and `desa` jobs (6) both partitions and every usable GPU type
  (the desa ones also 1 CPU, 8 GB and requeue); they started within 10 min.
- 06:16: **every cell is complete** (5,824 sampled cells, 53.5 h after the launch). The tick ended at 06:19 (3,056
  submissions for the 2,944 jobs) and its report job scored the last 401 cells: 8,768 of 8,768. `RESULTS.md`:
  sections 7-9 (evidence weight) written, status, short answer, sections 2 and 5 and the caveats updated.
- Checks after the end (CPU jobs): 5,824 `results.json` and 5,824 `host.txt`; the unit tests pass (14); every cell
  re-scored from the `results.json` on disk gives its stored `memorization.json` (8,768 cells, 0 differences; 2,000
  records per sampled cell, 1,319 per GSM8K cell).
- Cells computed twice, in all: 77 of the 262 cells computed at ch2263's sites (1.3 % of the cells). 56 at g3 and at
  a `fp64` / `gpu` node (g3 takes over a job that waits at `fp64`; a result on desa is not visible from ch2263's
  /home), 21 at g3 and `ch` at the same time. Each cell holds one complete run and its metrics were scored from that
  run (check above); the other copy stayed on ch2263's /home and was deleted with it.
- Clean-up: smoke outputs deleted here and on ch2263. On ch2263's /home: the outputs copy (871 MB; every result is in
  `outputs/` here, its 210 job logs were copied to `logs/`), the sets copy and the emptied checkpoint folder deleted
  (`syc_workspace`: 48 GB, against 92 GB at the quota incident); the code copy `s-flm-sctask` stays. No job of this
  experiment is left in a queue. Nothing is committed.

