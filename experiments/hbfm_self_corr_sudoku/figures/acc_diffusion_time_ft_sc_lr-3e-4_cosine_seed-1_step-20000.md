# HBFM arm-sc_lr-3e-4_sched-cosine_seed-1 (106-20000.ckpt): accuracy along the sampler (2000 validation boards, 180 steps, seed 3); empty-cell acc / board acc of the argmax at the diffusion time x (1 = decoded)

| sampler | x = 0 | x = 0.02 | x = 0.05 | x = 0.1 | x = 0.25 | x = 0.5 | x = 0.75 | x = 1 | best board acc (at x) |
|---|---|---|---|---|---|---|---|---|---|
| no clock (shared heat time) | 84.5 / 11.1 | 86.7 / 26.7 | 88.3 / 40.4 | 90.1 / 56.4 | 91.7 / 70.7 | 92.3 / 75.4 | 92.4 / 76.8 | 92.5 / 77.1 | 77.1 (x = 0.95) |
