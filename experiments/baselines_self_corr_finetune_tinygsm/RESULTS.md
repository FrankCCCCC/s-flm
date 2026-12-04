# Results

Setup: EXPERIMENT.md. 0k = the HF release checkpoint (250k steps at constant LR 3e-4); e1 / e2 = full / top-1
velocity (DUO T 1 / 1e-3).

## Notes

- DUO sc collapsed: 0 / 1319 at 10k on both evals, samples turn to token soup after the prompt (the release
  writes clean code). Its `val/nll` (original loss, data bridge) rose 0.054 (5k) -> 0.071 (10k) -> 0.212 (15k) ->
  0.624 (20k), vs the release's 0.0543. Stopped at ~20.5k steps on 2026-11-17 16:51Z (user's decision) to free
  GPUs for DUO ctrl; its 20k checkpoint is evaluated, there is no 30k point.
- S-FLM sc gains at 10k on e2 (23.8 vs 17.9 for both the init and ctrl) while its `val/nll` rises
  (0.081 at 2.5k -> 0.174 at 12.5k), then collapses like DUO sc: 1.4 / 5.5 at 20k, 0.8 / 2.1 at 30k (e1 / e2).
  Both sc runs use gamma 1 (no data-bridge rows).
- Soft mixing (`sc-g0.9` / `sc-g0.5` / `sc-g0.1`: that share of each micro-batch on the self-correction bridge, the
  rest on the data bridge) tests whether data-bridge rows stop the collapse: 6 runs submitted to GCP on 2026-11-18
  14:40Z (jobs 98-109, each run as a 4 x 1-GPU job and a single-VM job, whichever boots first), same recipe.
  Hardware by run: S-FLM g0.5, S-FLM g0.1, DUO g0.9 each on one 8 x A100 80 GB spot VM (per-GPU 64, no accumulation,
  ~1.4-1.9 steps/s); S-FLM g0.9, DUO g0.1 on 4 x 1-GPU A100 40 GB (per-GPU 32 x accumulation 4, ~0.48 steps/s);
  DUO g0.5: its first job (99, 4 x 1-GPU) hung at init (one rank never connected, timed out after 1 h, no steps);
  resubmitted 2026-11-18 21:30Z as job 132 (one 8 x A100 80 GB spot VM). All 6 runs complete 2026-11-19 08:39Z.
- Soft-mixing verdict (all 6 runs at 30k; one seed, one binomial standard error is ~1 point): no gamma beats ctrl at
  any step, and data-bridge rows only delay the collapse; the damage grows with gamma and with steps.
  - DUO: every gamma collapses. At 10k accuracy falls with gamma (e2: g0.1 17.0, g0.5 10.3, g0.9 3.0, g1 0.0, vs
    ctrl 32.6); by 20k all are below 1 % (g0.1: 0.3 / 0.9) and stay there at 30k (g0.1 0.5 / 0.8, g0.5 0.2 / 0.2,
    g0.9 0 / 0, vs ctrl 15.9 / 34.9). g0.1 is 3 of 32 rows per GPU on the self-correction bridge.
  - S-FLM: g0.1 = ctrl within noise at every step (30k: 11.4 / 17.1 vs 11.8 / 18.7). g0.5 has no 10k gain and
    declines steadily (e2 17.5 -> 14.1 -> 11.5). g0.9 is +2.0 on e2 at 10k (19.9 vs ctrl 17.9, about 1.3 standard
    errors of the difference; g1 23.8), then falls to 6.9 / 9.6 at 20k and 4.5 / 6.8 at 30k: slower than g1
    (0.8 / 2.1 at 30k), same direction. S-FLM's 10k gain needs gamma near 1 and no gamma keeps it.
- S-FLM ctrl is flat: train loss 0-12k unchanged, `val/nll` 0.1555 (5k) -> 0.1521 (10k), GSM8K = init through 30k.
  DUO ctrl is flat on e1 (15.2-15.9 vs init 16.0) and drifts up on e2: 32.4 -> 34.9 at 30k (+33 problems, about
  2 binomial standard errors of 1.3 points; one seed).
- DUO ctrl runs on desa, not GCP (GCP us-central1 A100 quota full and 80 GB VMs out of capacity all day):
  desa job 744839, 4 x A6000, per-GPU batch 32 x accumulation 4 = 512, the GCP code snapshot copied to
  `$SFM/s-flm-bsc`, same recipe and init; 2026-11-17 17:11Z -> 2026-11-18 12:50Z (19.7 h). Checkpoints in
  `outputs/baselines_self_corr_pretrain_tinygsm_desa/m-duo_arm-ctrl`; its evals (desa A6000, same commands) write to
  the canonical `m-duo_arm-ctrl/eval/`. Hardware differs from DUO sc (GCP A100).

## GSM8K accuracy (%, correct of 1319)

<!-- report:begin -->
4 sampling steps:

| run | eval | 0k | 10k | 20k | 30k |
|---|---|---:|---:|---:|---:|
| m-duo_arm-ctrl | e1 | 1.14 (15) | 1.06 (14) | 1.21 (16) | 0.83 (11) |
| m-duo_arm-ctrl | e2 | 4.09 (54) | 4.40 (58) | 4.55 (60) | 4.40 (58) |
| m-duo_arm-sc | e1 | 1.14 (15) | 0.00 (0) | 0.00 (0) |  |
| m-duo_arm-sc | e2 | 4.09 (54) | 0.00 (0) | 0.00 (0) |  |
| m-duo_arm-sc-g0.9 | e1 | 1.14 (15) | 0.08 (1) | 0.00 (0) | 0.00 (0) |
| m-duo_arm-sc-g0.9 | e2 | 4.09 (54) | 0.68 (9) | 0.00 (0) | 0.00 (0) |
| m-duo_arm-sc-g0.5 | e1 | 1.14 (15) | 0.38 (5) | 0.00 (0) | 0.00 (0) |
| m-duo_arm-sc-g0.5 | e2 | 4.09 (54) | 1.14 (15) | 0.00 (0) | 0.00 (0) |
| m-duo_arm-sc-g0.1 | e1 | 1.14 (15) | 0.23 (3) | 0.00 (0) | 0.00 (0) |
| m-duo_arm-sc-g0.1 | e2 | 4.09 (54) | 1.21 (16) | 0.00 (0) | 0.00 (0) |
| m-sfm_arm-ctrl | e1 | 4.62 (61) | 4.47 (59) | 4.17 (55) | 4.47 (59) |
| m-sfm_arm-ctrl | e2 | 9.55 (126) | 9.55 (126) | 9.17 (121) | 9.55 (126) |
| m-sfm_arm-sc | e1 | 4.62 (61) | 7.81 (103) | 1.14 (15) | 0.83 (11) |
| m-sfm_arm-sc | e2 | 9.55 (126) | 14.03 (185) | 4.09 (54) | 1.82 (24) |
| m-sfm_arm-sc-g0.9 | e1 | 4.62 (61) | 5.23 (69) | 2.43 (32) | 1.59 (21) |
| m-sfm_arm-sc-g0.9 | e2 | 9.55 (126) | 10.16 (134) | 5.61 (74) | 3.26 (43) |
| m-sfm_arm-sc-g0.5 | e1 | 4.62 (61) | 5.38 (71) | 3.49 (46) | 2.81 (37) |
| m-sfm_arm-sc-g0.5 | e2 | 9.55 (126) | 10.16 (134) | 6.37 (84) | 4.78 (63) |
| m-sfm_arm-sc-g0.1 | e1 | 4.62 (61) | 4.47 (59) | 4.40 (58) | 3.87 (51) |
| m-sfm_arm-sc-g0.1 | e2 | 9.55 (126) | 9.02 (119) | 8.57 (113) | 6.97 (92) |

8 sampling steps:

| run | eval | 0k | 10k | 20k | 30k |
|---|---|---:|---:|---:|---:|
| m-duo_arm-ctrl | e1 | 3.49 (46) | 3.11 (41) | 3.87 (51) | 4.32 (57) |
| m-duo_arm-ctrl | e2 | 13.12 (173) | 12.81 (169) | 12.05 (159) | 13.19 (174) |
| m-duo_arm-sc | e1 | 3.49 (46) | 0.00 (0) | 0.00 (0) |  |
| m-duo_arm-sc | e2 | 13.12 (173) | 0.00 (0) | 0.00 (0) |  |
| m-duo_arm-sc-g0.9 | e1 | 3.49 (46) | 0.30 (4) | 0.00 (0) | 0.00 (0) |
| m-duo_arm-sc-g0.9 | e2 | 13.12 (173) | 0.99 (13) | 0.00 (0) | 0.00 (0) |
| m-duo_arm-sc-g0.5 | e1 | 3.49 (46) | 0.91 (12) | 0.00 (0) | 0.00 (0) |
| m-duo_arm-sc-g0.5 | e2 | 13.12 (173) | 2.50 (33) | 0.08 (1) | 0.08 (1) |
| m-duo_arm-sc-g0.1 | e1 | 3.49 (46) | 1.36 (18) | 0.15 (2) | 0.15 (2) |
| m-duo_arm-sc-g0.1 | e2 | 13.12 (173) | 3.94 (52) | 0.15 (2) | 0.08 (1) |
| m-sfm_arm-ctrl | e1 | 8.34 (110) | 6.75 (89) | 8.42 (111) | 8.87 (117) |
| m-sfm_arm-ctrl | e2 | 13.27 (175) | 13.80 (182) | 13.12 (173) | 13.12 (173) |
| m-sfm_arm-sc | e1 | 8.34 (110) | 10.99 (145) | 1.59 (21) | 0.83 (11) |
| m-sfm_arm-sc | e2 | 13.27 (175) | 18.80 (248) | 4.55 (60) | 1.90 (25) |
| m-sfm_arm-sc-g0.9 | e1 | 8.34 (110) | 8.42 (111) | 4.55 (60) | 2.81 (37) |
| m-sfm_arm-sc-g0.9 | e2 | 13.27 (175) | 13.95 (184) | 7.81 (103) | 4.32 (57) |
| m-sfm_arm-sc-g0.5 | e1 | 8.34 (110) | 8.34 (110) | 6.75 (89) | 5.00 (66) |
| m-sfm_arm-sc-g0.5 | e2 | 13.27 (175) | 13.57 (179) | 9.78 (129) | 8.19 (108) |
| m-sfm_arm-sc-g0.1 | e1 | 8.34 (110) | 7.96 (105) | 7.43 (98) | 7.66 (101) |
| m-sfm_arm-sc-g0.1 | e2 | 13.27 (175) | 13.12 (173) | 11.68 (154) | 11.75 (155) |

16 sampling steps:

| run | eval | 0k | 10k | 20k | 30k |
|---|---|---:|---:|---:|---:|
| m-duo_arm-ctrl | e1 | 8.42 (111) | 7.58 (100) | 8.57 (113) | 7.81 (103) |
| m-duo_arm-ctrl | e2 | 22.82 (301) | 22.82 (301) | 22.29 (294) | 23.81 (314) |
| m-duo_arm-sc | e1 | 8.42 (111) | 0.00 (0) | 0.00 (0) |  |
| m-duo_arm-sc | e2 | 22.82 (301) | 0.00 (0) | 0.00 (0) |  |
| m-duo_arm-sc-g0.9 | e1 | 8.42 (111) | 0.83 (11) | 0.00 (0) | 0.00 (0) |
| m-duo_arm-sc-g0.9 | e2 | 22.82 (301) | 2.12 (28) | 0.00 (0) | 0.00 (0) |
| m-duo_arm-sc-g0.5 | e1 | 8.42 (111) | 1.21 (16) | 0.00 (0) | 0.23 (3) |
| m-duo_arm-sc-g0.5 | e2 | 22.82 (301) | 6.29 (83) | 0.00 (0) | 0.08 (1) |
| m-duo_arm-sc-g0.1 | e1 | 8.42 (111) | 3.18 (42) | 0.38 (5) | 0.53 (7) |
| m-duo_arm-sc-g0.1 | e2 | 22.82 (301) | 9.17 (121) | 0.08 (1) | 0.15 (2) |
| m-sfm_arm-ctrl | e1 | 9.86 (130) | 9.70 (128) | 9.10 (120) | 9.78 (129) |
| m-sfm_arm-ctrl | e2 | 15.01 (198) | 15.09 (199) | 14.56 (192) | 14.86 (196) |
| m-sfm_arm-sc | e1 | 9.86 (130) | 12.74 (168) | 1.44 (19) | 0.83 (11) |
| m-sfm_arm-sc | e2 | 15.01 (198) | 21.15 (279) | 5.53 (73) | 2.05 (27) |
| m-sfm_arm-sc-g0.9 | e1 | 9.86 (130) | 9.78 (129) | 5.38 (71) | 4.02 (53) |
| m-sfm_arm-sc-g0.9 | e2 | 15.01 (198) | 16.15 (213) | 9.17 (121) | 5.23 (69) |
| m-sfm_arm-sc-g0.5 | e1 | 9.86 (130) | 10.46 (138) | 7.88 (104) | 7.13 (94) |
| m-sfm_arm-sc-g0.5 | e2 | 15.01 (198) | 15.54 (205) | 12.36 (163) | 10.69 (141) |
| m-sfm_arm-sc-g0.1 | e1 | 9.86 (130) | 10.31 (136) | 10.61 (140) | 9.70 (128) |
| m-sfm_arm-sc-g0.1 | e2 | 15.01 (198) | 15.31 (202) | 14.86 (196) | 14.56 (192) |

32 sampling steps:

| run | eval | 0k | 10k | 20k | 30k |
|---|---|---:|---:|---:|---:|
| m-duo_arm-ctrl | e1 | 12.43 (164) | 10.92 (144) | 11.37 (150) | 12.13 (160) |
| m-duo_arm-ctrl | e2 | 29.72 (392) | 29.04 (383) | 28.20 (372) | 29.72 (392) |
| m-duo_arm-sc | e1 | 12.43 (164) | 0.00 (0) | 0.00 (0) |  |
| m-duo_arm-sc | e2 | 29.72 (392) | 0.00 (0) | 0.00 (0) |  |
| m-duo_arm-sc-g0.9 | e1 | 12.43 (164) | 1.44 (19) | 0.00 (0) | 0.00 (0) |
| m-duo_arm-sc-g0.9 | e2 | 29.72 (392) | 2.73 (36) | 0.00 (0) | 0.00 (0) |
| m-duo_arm-sc-g0.5 | e1 | 12.43 (164) | 2.88 (38) | 0.08 (1) | 0.15 (2) |
| m-duo_arm-sc-g0.5 | e2 | 29.72 (392) | 9.33 (123) | 0.08 (1) | 0.15 (2) |
| m-duo_arm-sc-g0.1 | e1 | 12.43 (164) | 3.64 (48) | 0.30 (4) | 1.14 (15) |
| m-duo_arm-sc-g0.1 | e2 | 29.72 (392) | 12.74 (168) | 1.29 (17) | 0.53 (7) |
| m-sfm_arm-ctrl | e1 | 10.77 (142) | 10.24 (135) | 10.92 (144) | 10.84 (143) |
| m-sfm_arm-ctrl | e2 | 16.15 (213) | 16.45 (217) | 16.00 (211) | 17.44 (230) |
| m-sfm_arm-sc | e1 | 10.77 (142) | 13.50 (178) | 1.29 (17) | 0.83 (11) |
| m-sfm_arm-sc | e2 | 16.15 (213) | 22.37 (295) | 5.53 (73) | 2.05 (27) |
| m-sfm_arm-sc-g0.9 | e1 | 10.77 (142) | 10.84 (143) | 5.91 (78) | 4.70 (62) |
| m-sfm_arm-sc-g0.9 | e2 | 16.15 (213) | 17.66 (233) | 9.55 (126) | 5.91 (78) |
| m-sfm_arm-sc-g0.5 | e1 | 10.77 (142) | 10.46 (138) | 9.55 (126) | 8.57 (113) |
| m-sfm_arm-sc-g0.5 | e2 | 16.15 (213) | 16.91 (223) | 13.12 (173) | 11.07 (146) |
| m-sfm_arm-sc-g0.1 | e1 | 10.77 (142) | 10.77 (142) | 11.07 (146) | 10.31 (136) |
| m-sfm_arm-sc-g0.1 | e2 | 16.15 (213) | 16.60 (219) | 16.22 (214) | 15.01 (198) |

64 sampling steps:

| run | eval | 0k | 10k | 20k | 30k |
|---|---|---:|---:|---:|---:|
| m-duo_arm-ctrl | e1 | 14.63 (193) | 13.80 (182) | 13.27 (175) | 13.65 (180) |
| m-duo_arm-ctrl | e2 | 31.46 (415) | 31.16 (411) | 32.37 (427) | 32.52 (429) |
| m-duo_arm-sc | e1 | 14.63 (193) | 0.00 (0) | 0.00 (0) |  |
| m-duo_arm-sc | e2 | 31.46 (415) | 0.00 (0) | 0.00 (0) |  |
| m-duo_arm-sc-g0.9 | e1 | 14.63 (193) | 1.21 (16) | 0.00 (0) | 0.00 (0) |
| m-duo_arm-sc-g0.9 | e2 | 31.46 (415) | 2.88 (38) | 0.00 (0) | 0.00 (0) |
| m-duo_arm-sc-g0.5 | e1 | 14.63 (193) | 3.41 (45) | 0.08 (1) | 0.08 (1) |
| m-duo_arm-sc-g0.5 | e2 | 31.46 (415) | 10.16 (134) | 0.15 (2) | 0.23 (3) |
| m-duo_arm-sc-g0.1 | e1 | 14.63 (193) | 4.93 (65) | 0.30 (4) | 0.38 (5) |
| m-duo_arm-sc-g0.1 | e2 | 31.46 (415) | 16.22 (214) | 0.91 (12) | 0.61 (8) |
| m-sfm_arm-ctrl | e1 | 11.37 (150) | 10.84 (143) | 10.99 (145) | 11.45 (151) |
| m-sfm_arm-ctrl | e2 | 17.06 (225) | 17.29 (228) | 16.38 (216) | 18.20 (240) |
| m-sfm_arm-sc | e1 | 11.37 (150) | 14.10 (186) | 1.36 (18) | 0.76 (10) |
| m-sfm_arm-sc | e2 | 17.06 (225) | 23.50 (310) | 5.61 (74) | 2.20 (29) |
| m-sfm_arm-sc-g0.9 | e1 | 11.37 (150) | 10.92 (144) | 6.52 (86) | 4.55 (60) |
| m-sfm_arm-sc-g0.9 | e2 | 17.06 (225) | 18.27 (241) | 9.86 (130) | 6.44 (85) |
| m-sfm_arm-sc-g0.5 | e1 | 11.37 (150) | 11.30 (149) | 10.08 (133) | 8.87 (117) |
| m-sfm_arm-sc-g0.5 | e2 | 17.06 (225) | 17.36 (229) | 13.65 (180) | 11.22 (148) |
| m-sfm_arm-sc-g0.1 | e1 | 11.37 (150) | 11.30 (149) | 11.98 (158) | 10.99 (145) |
| m-sfm_arm-sc-g0.1 | e2 | 17.06 (225) | 16.76 (221) | 16.83 (222) | 15.62 (206) |

128 sampling steps:

| run | eval | 0k | 10k | 20k | 30k |
|---|---|---:|---:|---:|---:|
| m-duo_arm-ctrl | e1 | 15.39 (203) | 15.47 (204) | 16.68 (220) | 14.94 (197) |
| m-duo_arm-ctrl | e2 | 34.12 (450) | 34.87 (460) | 35.03 (462) | 35.33 (466) |
| m-duo_arm-sc | e1 | 15.39 (203) | 0.00 (0) | 0.00 (0) |  |
| m-duo_arm-sc | e2 | 34.12 (450) | 0.00 (0) | 0.00 (0) |  |
| m-duo_arm-sc-g0.9 | e1 | 15.39 (203) | 1.44 (19) | 0.00 (0) | 0.00 (0) |
| m-duo_arm-sc-g0.9 | e2 | 34.12 (450) | 3.18 (42) | 0.00 (0) | 0.00 (0) |
| m-duo_arm-sc-g0.5 | e1 | 15.39 (203) | 4.17 (55) | 0.08 (1) | 0.08 (1) |
| m-duo_arm-sc-g0.5 | e2 | 34.12 (450) | 12.43 (164) | 0.00 (0) | 0.30 (4) |
| m-duo_arm-sc-g0.1 | e1 | 15.39 (203) | 7.13 (94) | 0.61 (8) | 0.68 (9) |
| m-duo_arm-sc-g0.1 | e2 | 34.12 (450) | 19.64 (259) | 1.29 (17) | 0.45 (6) |
| m-sfm_arm-ctrl | e1 | 12.13 (160) | 10.92 (144) | 11.52 (152) | 11.83 (156) |
| m-sfm_arm-ctrl | e2 | 17.82 (235) | 17.51 (231) | 16.91 (223) | 18.57 (245) |
| m-sfm_arm-sc | e1 | 12.13 (160) | 14.94 (197) | 1.36 (18) | 0.83 (11) |
| m-sfm_arm-sc | e2 | 17.82 (235) | 23.96 (316) | 5.91 (78) | 2.12 (28) |
| m-sfm_arm-sc-g0.9 | e1 | 12.13 (160) | 10.99 (145) | 6.67 (88) | 4.32 (57) |
| m-sfm_arm-sc-g0.9 | e2 | 17.82 (235) | 19.79 (261) | 9.86 (130) | 6.67 (88) |
| m-sfm_arm-sc-g0.5 | e1 | 12.13 (160) | 11.52 (152) | 10.16 (134) | 9.02 (119) |
| m-sfm_arm-sc-g0.5 | e2 | 17.82 (235) | 17.97 (237) | 14.25 (188) | 11.22 (148) |
| m-sfm_arm-sc-g0.1 | e1 | 12.13 (160) | 11.30 (149) | 12.05 (159) | 11.30 (149) |
| m-sfm_arm-sc-g0.1 | e2 | 17.82 (235) | 17.06 (225) | 17.13 (226) | 16.45 (217) |

180 sampling steps:

| run | eval | 0k | 10k | 20k | 30k |
|---|---|---:|---:|---:|---:|
| m-duo_arm-ctrl | e1 | 16.00 (211) | 15.31 (202) | 15.16 (200) | 15.92 (210) |
| m-duo_arm-ctrl | e2 | 32.37 (427) | 32.60 (430) | 33.74 (445) | 34.87 (460) |
| m-duo_arm-sc | e1 | 16.00 (211) | 0.00 (0) | 0.00 (0) |  |
| m-duo_arm-sc | e2 | 32.37 (427) | 0.00 (0) | 0.00 (0) |  |
| m-duo_arm-sc-g0.9 | e1 | 16.00 (211) | 1.14 (15) | 0.00 (0) | 0.00 (0) |
| m-duo_arm-sc-g0.9 | e2 | 32.37 (427) | 3.03 (40) | 0.00 (0) | 0.00 (0) |
| m-duo_arm-sc-g0.5 | e1 | 16.00 (211) | 4.78 (63) | 0.00 (0) | 0.15 (2) |
| m-duo_arm-sc-g0.5 | e2 | 32.37 (427) | 10.31 (136) | 0.08 (1) | 0.15 (2) |
| m-duo_arm-sc-g0.1 | e1 | 16.00 (211) | 6.37 (84) | 0.30 (4) | 0.53 (7) |
| m-duo_arm-sc-g0.1 | e2 | 32.37 (427) | 16.98 (224) | 0.91 (12) | 0.76 (10) |
| m-sfm_arm-ctrl | e1 | 11.98 (158) | 10.99 (145) | 11.60 (153) | 11.83 (156) |
| m-sfm_arm-ctrl | e2 | 17.89 (236) | 17.89 (236) | 16.60 (219) | 18.65 (246) |
| m-sfm_arm-sc | e1 | 11.98 (158) | 15.01 (198) | 1.36 (18) | 0.83 (11) |
| m-sfm_arm-sc | e2 | 17.89 (236) | 23.81 (314) | 5.53 (73) | 2.12 (28) |
| m-sfm_arm-sc-g0.9 | e1 | 11.98 (158) | 11.37 (150) | 6.90 (91) | 4.47 (59) |
| m-sfm_arm-sc-g0.9 | e2 | 17.89 (236) | 19.86 (262) | 9.55 (126) | 6.75 (89) |
| m-sfm_arm-sc-g0.5 | e1 | 11.98 (158) | 11.30 (149) | 10.16 (134) | 8.95 (118) |
| m-sfm_arm-sc-g0.5 | e2 | 17.89 (236) | 17.51 (231) | 14.10 (186) | 11.52 (152) |
| m-sfm_arm-sc-g0.1 | e1 | 11.98 (158) | 11.30 (149) | 11.98 (158) | 11.37 (150) |
| m-sfm_arm-sc-g0.1 | e2 | 17.89 (236) | 16.98 (224) | 17.59 (232) | 17.06 (225) |

1024 sampling steps:

| run | eval | 0k | 10k | 20k | 30k |
|---|---|---:|---:|---:|---:|
| m-duo_arm-ctrl | e1 | 17.06 (225) | 16.83 (222) | 18.20 (240) | 14.56 (192) |
| m-duo_arm-ctrl | e2 | 35.48 (468) | 36.54 (482) | 37.76 (498) | 37.30 (492) |
| m-duo_arm-sc | e1 | 17.06 (225) | 0.00 (0) | 0.00 (0) |  |
| m-duo_arm-sc | e2 | 35.48 (468) | 0.00 (0) | 0.00 (0) |  |
| m-duo_arm-sc-g0.9 | e1 | 17.06 (225) | 1.44 (19) | 0.00 (0) | 0.00 (0) |
| m-duo_arm-sc-g0.9 | e2 | 35.48 (468) | 4.17 (55) | 0.00 (0) | 0.00 (0) |
| m-duo_arm-sc-g0.5 | e1 | 17.06 (225) | 5.23 (69) | 0.08 (1) | 0.23 (3) |
| m-duo_arm-sc-g0.5 | e2 | 35.48 (468) | 12.81 (169) | 0.15 (2) | 0.08 (1) |
| m-duo_arm-sc-g0.1 | e1 | 17.06 (225) | 6.37 (84) | 0.53 (7) | 0.53 (7) |
| m-duo_arm-sc-g0.1 | e2 | 35.48 (468) | 20.62 (272) | 0.83 (11) | 1.36 (18) |
| m-sfm_arm-ctrl | e1 | 12.36 (163) | 11.37 (150) | 11.83 (156) | 11.22 (148) |
| m-sfm_arm-ctrl | e2 | 18.12 (239) | 17.97 (237) | 17.66 (233) | 18.80 (248) |
| m-sfm_arm-sc | e1 | 12.36 (163) | 14.94 (197) | 1.36 (18) | 0.83 (11) |
| m-sfm_arm-sc | e2 | 18.12 (239) | 24.56 (324) | 5.61 (74) | 2.20 (29) |
| m-sfm_arm-sc-g0.9 | e1 | 12.36 (163) | 11.52 (152) | 7.13 (94) | 4.93 (65) |
| m-sfm_arm-sc-g0.9 | e2 | 18.12 (239) | 19.86 (262) | 9.78 (129) | 6.90 (91) |
| m-sfm_arm-sc-g0.5 | e1 | 12.36 (163) | 11.68 (154) | 10.46 (138) | 8.87 (117) |
| m-sfm_arm-sc-g0.5 | e2 | 18.12 (239) | 18.12 (239) | 14.94 (197) | 11.30 (149) |
| m-sfm_arm-sc-g0.1 | e1 | 12.36 (163) | 11.45 (151) | 11.98 (158) | 11.52 (152) |
| m-sfm_arm-sc-g0.1 | e2 | 18.12 (239) | 17.29 (228) | 18.04 (238) | 17.29 (228) |
<!-- report:end -->

## Sampling steps: 1024 and 4-128 (2026-11-20, tables above)

- 1024 vs 180 steps: DUO's working checkpoints gain 1-4 points, S-FLM < 1; no ranking changes, the collapsed arms stay
  collapsed.
- Fewer steps: S-FLM `sc` at 10k is the only checkpoint that accelerates: at 8 steps it scores 18.8 (e2) / 11.0 (e1),
  ctrl's 180-step accuracy (17.9 / 11.0), and it is +3 to +5 above ctrl at every step count; it collapses by 20k as at
  180 steps. No other S-FLM arm and no DUO arm reaches ctrl's accuracy at any step count. DUO itself needs >= 128
  steps (4 steps: 1 % e1, 4 % e2).
