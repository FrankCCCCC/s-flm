# HBFM arm-ctrl_seed-1 (106-20000.ckpt): accuracy along the sampler (2000 validation boards, 180 steps, seed 3); empty-cell acc / board acc of the argmax at the diffusion time x (1 = decoded)

| sampler | x = 0 | x = 0.02 | x = 0.05 | x = 0.1 | x = 0.25 | x = 0.5 | x = 0.75 | x = 1 | best board acc (at x) |
|---|---|---|---|---|---|---|---|---|---|
| no clock (shared heat time) | 85.1 / 11.4 | 86.3 / 27.5 | 87.4 / 41.9 | 88.3 / 53.4 | 88.9 / 61.7 | 89.0 / 63.5 | 89.0 / 63.7 | 89.0 / 63.8 | 63.8 (x = 0.83) |
