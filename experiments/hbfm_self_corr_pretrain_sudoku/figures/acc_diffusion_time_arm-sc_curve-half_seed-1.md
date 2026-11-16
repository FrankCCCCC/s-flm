# HBFM arm-sc_curve-half_seed-1 (106-20000.ckpt): accuracy along the sampler (2000 validation boards, 180 steps, seed 3); empty-cell acc / board acc of the argmax at the diffusion time x (1 = decoded)

| sampler | x = 0 | x = 0.02 | x = 0.05 | x = 0.1 | x = 0.25 | x = 0.5 | x = 0.75 | x = 1 | best board acc (at x) |
|---|---|---|---|---|---|---|---|---|---|
| no clock (shared heat time) | 81.3 / 2.1 | 81.9 / 10.5 | 83.4 / 20.2 | 85.3 / 33.7 | 87.6 / 50.5 | 88.7 / 58.5 | 88.9 / 60.9 | 89.1 / 61.9 | 62.0 (x = 0.99) |
