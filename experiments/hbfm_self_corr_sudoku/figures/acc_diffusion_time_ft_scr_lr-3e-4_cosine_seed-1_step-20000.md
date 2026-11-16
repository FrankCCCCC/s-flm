# HBFM arm-scr_lr-3e-4_sched-cosine_seed-1 (106-20000.ckpt): accuracy along the sampler (2000 validation boards, 180 steps, seed 3); empty-cell acc / board acc of the argmax at the diffusion time x (1 = decoded)

| sampler | x = 0 | x = 0.02 | x = 0.05 | x = 0.1 | x = 0.25 | x = 0.5 | x = 0.75 | x = 1 | best board acc (at x) |
|---|---|---|---|---|---|---|---|---|---|
| no clock (shared heat time) | 83.2 / 11.7 | 84.6 / 19.2 | 85.7 / 28.1 | 86.8 / 40.2 | 88.0 / 53.2 | 88.5 / 58.8 | 88.6 / 60.5 | 88.6 / 61.0 | 61.0 (x = 0.99) |
