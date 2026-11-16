# HBFM arm-sc_lr-3e-4_sched-cosine_seed-1_steps-10000 (53-10000.ckpt): accuracy along the sampler (2000 validation boards, 180 steps, seed 3); empty-cell acc / board acc of the argmax at the diffusion time x (1 = decoded)

| sampler | x = 0 | x = 0.02 | x = 0.05 | x = 0.1 | x = 0.25 | x = 0.5 | x = 0.75 | x = 1 | best board acc (at x) |
|---|---|---|---|---|---|---|---|---|---|
| no clock (shared heat time) | 84.9 / 10.0 | 86.9 / 24.2 | 88.7 / 39.1 | 90.3 / 56.4 | 91.7 / 70.7 | 92.2 / 75.3 | 92.3 / 76.8 | 92.4 / 77.0 | 77.0 (x = 0.99) |
