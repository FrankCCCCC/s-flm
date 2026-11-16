# HBFM arm-sc5k_lr-3e-4_sched-cosine_seed-1 (106-20000.ckpt): accuracy along the sampler (2000 validation boards, 180 steps, seed 3); empty-cell acc / board acc of the argmax at the diffusion time x (1 = decoded)

| sampler | x = 0 | x = 0.02 | x = 0.05 | x = 0.1 | x = 0.25 | x = 0.5 | x = 0.75 | x = 1 | best board acc (at x) |
|---|---|---|---|---|---|---|---|---|---|
| no clock (shared heat time) | 82.9 / 9.9 | 84.0 / 15.0 | 84.9 / 19.9 | 85.9 / 27.7 | 87.6 / 40.6 | 88.8 / 50.8 | 89.3 / 54.8 | 89.5 / 56.5 | 56.5 (x = 0.99) |
