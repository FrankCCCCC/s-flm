# HBFM arm-scs_curve-half_seed-1 (106-20000.ckpt): accuracy along the sampler (2000 validation boards, 180 steps, seed 3); empty-cell acc / board acc of the argmax at the diffusion time x (1 = decoded)

| sampler | x = 0 | x = 0.02 | x = 0.05 | x = 0.1 | x = 0.25 | x = 0.5 | x = 0.75 | x = 1 | best board acc (at x) |
|---|---|---|---|---|---|---|---|---|---|
| no clock (shared heat time) | 81.5 / 1.4 | 82.0 / 10.1 | 83.5 / 21.6 | 85.4 / 34.5 | 87.6 / 51.4 | 88.5 / 58.9 | 88.6 / 60.9 | 88.6 / 61.4 | 61.4 (x = 0.99) |
