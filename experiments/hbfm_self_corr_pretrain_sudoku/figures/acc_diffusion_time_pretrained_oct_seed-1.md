# HBFM cb-4_mode-exp_rate-3_k-0.5_ub-na_tm-6_fwd-horo_lr-3e-4_seed-1 (last.ckpt): accuracy along the sampler (2000 validation boards, 180 steps, seed 3); empty-cell acc / board acc of the argmax at the diffusion time x (1 = decoded)

| sampler | x = 0 | x = 0.02 | x = 0.05 | x = 0.1 | x = 0.25 | x = 0.5 | x = 0.75 | x = 1 | best board acc (at x) |
|---|---|---|---|---|---|---|---|---|---|
| no clock (shared heat time) | 85.6 / 12.5 | 86.8 / 28.9 | 88.0 / 43.4 | 88.8 / 55.4 | 89.3 / 64.3 | 89.3 / 65.5 | 89.4 / 65.7 | 89.4 / 65.8 | 65.8 (x = 0.91) |
