# HBFM arm-ctrl_lr-3e-4_sched-cosine_seed-1 (106-20000.ckpt): accuracy along the sampler (2000 validation boards, 180 steps, seed 3); empty-cell acc / board acc of the argmax at the diffusion time x (1 = decoded)

| sampler | x = 0 | x = 0.02 | x = 0.05 | x = 0.1 | x = 0.25 | x = 0.5 | x = 0.75 | x = 1 | best board acc (at x) |
|---|---|---|---|---|---|---|---|---|---|
| no clock (shared heat time) | 83.2 / 11.7 | 86.1 / 29.5 | 87.2 / 38.6 | 88.1 / 49.4 | 89.1 / 60.2 | 89.3 / 63.8 | 89.3 / 64.3 | 89.3 / 64.5 | 64.5 (x = 0.83) |
