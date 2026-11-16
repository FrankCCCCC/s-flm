# GOAL

Read Agent.md. I want to implement self-correction training. The hypo is that the current HBFM is suffering from exposure bias, which means the bridges during training $q(z_t | z_s, x=v)$ (where $v$ is the correct answer) and inference $q(z_t | z_s, x=f_{\theta}(z_s))$ (where $f_{\theta}$ is model prediction) are different, causing the model cannot correct the wrong sudoku prediction. Therefore, what I want to do is use the model prediction at the first timestep $t=0$ (near noise) as target $x=f_{\theta}(z_0)$. Then, load a pre-trained HBFM on sudoku hard and fine-tune with CE loss with bridge from $q(z_t | z_s, x=f_{\theta}(z_s))$. Theoretically, it should learn to correct the wrong prediction.

For implementation, modify the trainer/trainer_base.py to achieve this. Then, load the best checkpoint for HBFM sudoku hard and fine-tune it with CE loss (target = $v$, correct answer) and bridge $q(z_t | z_s, x=f_{\theta}(z_0))$. The best checkpoint with cartesian coordimate should have 59% acc over 3 seeds average onsudoku hard. Tell me which checkpoint you find.

Coduct the experiment on desa, 20280ti, you might need to tune the LR and LR sched a little bit to prevent catastrophic forgetting.

## HBFM, Sudoku Exp: Setting Up

- Data: Sudoku, **48k train / 2k val** per difficulty (seed 42)
  - Difficulties: {hard 30}
- Model (DiT, *tiny*): Width **512**, Depth **8**, Heads **8** (~28.6M)
---

## HBFM, Sudoku Exp: Setting Up

- Training
  - Training Steps: **20k**, Batch Size: **256**, Max Seq Len: **180**, bf16, EMA 0.9999
  - Optimizer: AdamW
    - LR: 3e‑4 by default, tune it
    - Weight Decay: 0.0, Betas: (0.9, 0.999), eps: 1e-8, Gradient Clip: 1.0
  - noise scheduler: {log-linear}
  - All use cross entropy loss
  - 3 radom seeds: {1, 2, 3}, take averge

---

## HBFM, Sudoku Exp: Setting Up

- Evaluation
  - Exact-velocity, top_k_v = -1 (avg across vocab), 180 sampling steps
  - Greedy decoding for last sampling step
