# HBFM arm-sc_curve-rise_seed-1 (106-20000.ckpt): accuracy along the sampler (2000 validation boards, 180 steps, seed 3); empty-cell acc / board acc of the argmax at the diffusion time x (1 = decoded)

| sampler | x = 0 | x = 0.02 | x = 0.05 | x = 0.1 | x = 0.25 | x = 0.5 | x = 0.75 | x = 1 | best board acc (at x) |
|---|---|---|---|---|---|---|---|---|---|
| no clock (shared heat time) | 82.5 / 3.1 | 84.6 / 11.9 | 86.8 / 25.8 | 89.0 / 44.1 | 91.1 / 63.9 | 91.7 / 71.0 | 91.9 / 72.4 | 91.9 / 73.0 | 73.0 (x = 0.93) |
