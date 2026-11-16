# HBFM arm-scs_lr-3e-4_sched-cosine_seed-1 (106-20000.ckpt): accuracy along the sampler (2000 validation boards, 180 steps, seed 3); empty-cell acc / board acc of the argmax at the diffusion time x (1 = decoded)

| sampler | x = 0 | x = 0.02 | x = 0.05 | x = 0.1 | x = 0.25 | x = 0.5 | x = 0.75 | x = 1 | best board acc (at x) |
|---|---|---|---|---|---|---|---|---|---|
| no clock (shared heat time) | 84.6 / 11.1 | 86.7 / 27.3 | 88.5 / 42.4 | 89.9 / 57.2 | 91.4 / 69.9 | 91.7 / 73.8 | 91.8 / 74.4 | 91.8 / 74.8 | 74.9 (x = 0.98) |
