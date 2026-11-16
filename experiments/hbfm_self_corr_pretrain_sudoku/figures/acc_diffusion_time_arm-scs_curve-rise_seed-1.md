# HBFM arm-scs_curve-rise_seed-1 (106-20000.ckpt): accuracy along the sampler (2000 validation boards, 180 steps, seed 3); empty-cell acc / board acc of the argmax at the diffusion time x (1 = decoded)

| sampler | x = 0 | x = 0.02 | x = 0.05 | x = 0.1 | x = 0.25 | x = 0.5 | x = 0.75 | x = 1 | best board acc (at x) |
|---|---|---|---|---|---|---|---|---|---|
| no clock (shared heat time) | 80.7 / 1.1 | 82.6 / 5.9 | 84.4 / 14.4 | 86.7 / 31.6 | 89.3 / 55.8 | 89.9 / 65.0 | 90.0 / 66.3 | 90.0 / 66.8 | 66.8 (x = 0.99) |
