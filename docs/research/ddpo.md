# DDPO Implementation Reference (pixel-art diffusion RL)

Research date: 2026-12-02. Every substantive claim below is tagged with the URL it was retrieved from during this session. Statements marked **ARITHMETIC** are our own computations, not sourced facts. Items marked **UNVERIFIED** could not be confirmed from retrieved sources and are flagged as guesses or open questions.

Target project (for translation purposes): small text-to-pixel-art generator — pixel-space DDPM, 16x16 RGB, eps-prediction, cosine betas over 1000 steps with logSNR shift +2.77, cross-attention U-Net (~14M params) conditioned on live `openai/clip-vit-base-patch32` features (pooled + sequence + mask), CFG trained with 10% context dropout, EMA 0.999, AdamW wd 0.01, bf16 autocast, 1.6M sprites, per-epoch checkpoints, single-file plain-PyTorch trainer (no HF diffusers), inference via deterministic DDIM-style sampler, ~32 steps, with CFG. Candidate reward: deterministic pixel scoring (palette membership, silhouette connectivity, background/outline validity, fill ratio, symmetry) + CLIP text-image cosine.

Primary sources fetched in full/partial this session:

- DDPO paper (Black et al. 2023, arXiv 2305.13301v4): https://arxiv.org/abs/2305.13301 , HTML https://arxiv.org/html/2305.13301v4
- DPOK paper (Fan et al. 2023, arXiv 2305.16381v3): https://arxiv.org/abs/2305.16381 , HTML https://arxiv.org/html/2305.16381v3
- TRL DDPOTrainer source (tag v0.7.11): https://github.com/huggingface/trl/blob/v0.7.11/trl/trainer/ddpo_trainer.py , DDPOConfig defaults https://github.com/huggingface/trl/blob/v0.7.11/trl/trainer/ddpo_config.py , pipeline w/ logprob https://github.com/huggingface/trl/blob/v0.7.11/trl/models/modeling_sd_base.py
- Official DDPO reference implementation (kvablack/ddpo-pytorch): https://github.com/kvablack/ddpo-pytorch , train script https://github.com/kvablack/ddpo-pytorch/blob/main/scripts/train.py , config https://github.com/kvablack/ddpo-pytorch/blob/main/config/base.py
- TRL blog "Finetune Stable Diffusion Models with DDPO via TRL": https://huggingface.co/blog/trl-ddpo
- DiffCon / LS-MDP critique (arXiv 2603.06981): https://arxiv.org/html/2603.06981
- HRF mode-collapse paper (arXiv 2410.08315): https://arxiv.org/abs/2410.08315 , HTML https://arxiv.org/html/2410.08315v1
- DRaFT (arXiv 2309.17400): https://arxiv.org/abs/2309.17400
- TRL GitHub issues (linked inline below).

---

## 1. Exact DDPO algorithm

### 1.1 Denoising as an MDP (sourced)

DDPO maps the reverse chain to a T-horizon MDP (https://arxiv.org/html/2305.13301v4, Sec. 4.3):

- state `s_t = (c, t, x_t)` (condition, timestep, current noisy image)
- action `a_t = x_{t-1}` (the *entire next image*, not the noise)
- policy `pi(a_t|s_t) = p_theta(x_{t-1} | x_t, c)`
- transition: deterministic — `P(s_{t+1}|s_t,a_t) = (delta_c, delta_{t-1}, delta_{x_{t-1}})`
- initial: `(p(c), delta_T, N(0,I))`
- reward: `R = r(x_0, c)` at the final step only, 0 otherwise.

DPOK formulates the identical MDP (https://arxiv.org/html/2305.16381v3, Sec. 4.1, Eq. 4), and adds a footnote that matters for us: *"We keep the covariance in DDPM as constant, Sigma_t = Sigma, and only train mu_theta... This would naturally provide a stochastic policy for online exploration."*

The policy becomes an **isotropic Gaussian because of the fixed-variance sampler** (Eq. 2 of the paper): `p_theta(x_{t-1}|x_t,c) = N(x_{t-1}; mu_theta(x_t,c,t), sigma_t^2 I)`, "most popular samplers use an isotropic Gaussian reverse process with a fixed timestep-dependent variance" (https://arxiv.org/html/2305.13301v4, Sec. 3.1). The variance is **fixed, not learned** — DDPO trains only the mean (eps-prediction), consistent with DPOK's footnote above and with the TRL implementation which reuses the DDIM scheduler's analytic variance (below).

### 1.2 Per-step "logprob of the action" (the exact formula, sourced)

The TRL/DDPO-pytorch implementation computes, per step, the **per-pixel-mean Gaussian log-density** (the paper text itself defers this to code):

From https://github.com/huggingface/trl/blob/v0.7.11/trl/models/modeling_sd_base.py (`scheduler_step`, lines near "log prob of prev_sample given prev_sample_mean and std_dev_t"):

```
prev_sample_mean = sqrt(abar_{t-1}) * x0_pred + sqrt(1 - abar_{t-1} - std^2) * eps_pred
std_dev_t        = eta * sqrt( (1-abar_{t-1})/(1-abar_t) * beta_t )      # beta_t = 1 - abar_t/abar_{t-1}
log_prob         = -(x_{t-1} - prev_sample_mean)^2 / (2*std_dev_t^2) - log(std_dev_t) - log(sqrt(2*pi))
log_prob         = log_prob.mean(dim=1..)     # MEAN over all non-batch dims (per pixel, not sum!)
```

The variance is the DDIM-scheduler variance with `eta` scaling (identical `_get_variance` math as diffusers DDIM: https://github.com/huggingface/diffusers/blob/v0.25.0/src/diffusers/schedulers/scheduling_ddim.py). `eta=1` reproduces the DDPM ancestral (posterior) variance; `eta=0` gives deterministic DDIM with **zero std, where this log-prob is undefined** — i.e., the stochastic sampler is not an implementation detail, it *is* the policy. The official repo config states it directly: "eta ... 0.0 being fully deterministic and 1.0 being equivalent to the DDPM sampler" (https://github.com/kvablack/ddpo-pytorch/blob/main/config/base.py). TRL defaults `sample_eta = 1.0` (https://github.com/huggingface/trl/blob/v0.7.11/trl/trainer/ddpo_config.py).

The TRL blog prints the same density: `l(mu, s^2; x) = -n/2 log(2pi) - n/2 log(s^2) - 1/(2 s^2) * sum (x_i - mu)^2` (https://huggingface.co/blog/trl-ddpo) — but note the *code* divides by the sum and then averages over pixels (per-pixel log-density). **This matters: because the stored logprob is a per-pixel mean, the PPO ratio `exp(logp - logp_old)` stays extremely close to 1, which is why the published clip range is tiny (1e-4; "we need to use a very small clip range compared to standard RL tasks", https://arxiv.org/html/2305.13301v4, App. D.1). If we store the summed log-density over all 768 pixels we must re-tune clip_range or ratios explode.** (Derivation from the two sourced facts; labeled as reasoning.)

Translation to our eps-model, per rollout step on the 32-step sub-grid of our 1000-step cosine+shifted schedule (all formulas from the two scheduler sources above, using our `abar_t` values at the sub-sampled indices):

```
x0_pred   = (x_t - sqrt(1-abar_t) * eps_theta(x_t,t,c)) / sqrt(abar_t)     # eps-prediction
sigma_t^2 = eta^2 * (1-abar_{t-1})/(1-abar_t) * (1 - abar_t/abar_{t-1})    # eta=1 -> ancestral-equivalent
mean      = sqrt(abar_{t-1}) * clip(x0_pred) + sqrt(1-abar_{t-1}-sigma_t^2) * eps_theta
x_{t-1}   = mean + sigma_t * z,  z~N(0,I)
logp_t    = mean-over-pixels[ -(x_{t-1}-mean)^2/(2 sigma_t^2) - log sigma_t - 0.5 log(2 pi) ]
```

Caveat: TRL's DDIM pipeline `clip_sample=True` clips `x0_pred` to [-1,1] inside both sampling and training logprob recomputation (same source file); if we keep pixel values bounded we must apply the identical clip in both places or the recomputed logprobs won't match the stored ones. (Code-observation reasoning.)

### 1.3 Objectives (sourced)

DDPO has two published variants (https://arxiv.org/html/2305.13301v4, Sec. 4.3):

- **DDPO_SF (REINFORCE / score-function estimator):**
  `grad J = E[ sum_t grad_theta log p_theta(x_{t-1}|x_t,c) * r(x_0,c) ]` — one gradient step per data-collection round.
- **DDPO_IS (importance-sampled, PPO-style clipping):**
  `grad J = E[ sum_t (p_theta/p_theta_old) grad_theta log p_theta(...) * r ]`, implemented as the PPO clipped surrogate
  `loss = mean( max( -A*ratio, -A*clamp(ratio, 1-eps, 1+eps) ) )`, `ratio = exp(logp_theta - logp_old)`, with `eps = 1e-4` for all experiments. (Paper App. D.1; code: https://github.com/kvablack/ddpo-pytorch/blob/main/scripts/train.py and https://github.com/huggingface/trl/blob/v0.7.11/trl/trainer/ddpo_trainer.py `calculate_loss`/`loss`.)

Both use the **terminal-reward-only** credit assignment implied by the MDP: every one of the T per-step logprobs is weighted by the same final-image reward/advantage (sourced from the MDP reward definition, Sec. 4.3).

### 1.4 Advantage / baseline handling (sourced)

- Rewards are **normalized per prompt** ("we normalize the rewards on a per-context basis... normalization by a running mean and standard deviation that is tracked for each prompt independently" — https://arxiv.org/html/2305.13301v4, App. D.3).
- Implementation: `PerPromptStatTracker` with buffer size and min-count; when a prompt's buffer has fewer than `min_count` entries, fall back to batch mean/std (https://github.com/kvablack/ddpo-pytorch/blob/main/config/base.py: `buffer_size=16, min_count=16`; same defaults in TRL: https://github.com/huggingface/trl/blob/v0.7.11/trl/trainer/ddpo_config.py `per_prompt_stat_tracking_buffer_size=16, min_count=16`).
- **TRL gotcha:** `per_prompt_stat_tracking` defaults to **False** in `DDPOConfig`, in which case advantage = `(r - batch_mean)/(batch_std + 1e-8)` over the whole batch (source above; fallback formula in ddpo_trainer.py). The published blog example enables it explicitly (`--per_prompt_stat_tracking=True --per_prompt_stat_tracking_buffer_size=32`, example command inside https://github.com/huggingface/trl/issues/1404).
- Advantages are additionally clipped to `±train_adv_clip_max` (default 5) before the loss (https://github.com/huggingface/trl/blob/v0.7.11/trl/trainer/ddpo_trainer.py).
- Timestep handling during training: for each sample, the T stored timesteps are **shuffled independently** and only the first `int(sample_num_steps * train_timestep_fraction)` are trained per inner epoch (ddpo_trainer.py `_train_batched_samples` + `num_train_timesteps` computation).

### 1.5 KL penalty to the reference model — what is and is not in DDPO (sourced)

**DDPO uses no KL penalty.** "Unlike DPOK, we do not employ KL regularization." (https://arxiv.org/html/2305.13301v4, App. C). Their overoptimization discussion (App. A) says KL-regularization is a common strategy but cites Gao et al. 2022's finding that "existing solutions, including KL-regularization, may be empirically equivalent to early stopping", and states that DDPO instead relies on **manual early stopping** (pick the last checkpoint before deterioration).

The only "KL" in TRL's DDPOTrainer is a **diagnostic PPO approx-KL to the old (sampling) policy**, never a loss term: `approx_kl = 0.5 * mean((logp_theta - logp_old)^2)` (https://github.com/huggingface/trl/blob/v0.7.11/trl/trainer/ddpo_trainer.py `calculate_loss`). `DDPOConfig` has no KL coefficient at all (source file above).

**DPOK** is the KL-regularized relative: it penalizes an **upper bound** on the final-image KL to the pretrained model by a **sum of per-step transition KLs** (Lemma 4.2, Eq. 7-8):
`E_z[KL(p_theta(x_0|z) || p_pre(x_0|z))] <= E_z[ sum_t E_{x_t~p_theta} KL(p_theta(x_{t-1}|x_t,z) || p_pre(x_{t-1}|x_t,z)) ]` (https://arxiv.org/html/2305.16381v3, Sec. 4.1).
Because both transitions are Gaussians with the **same fixed variance**, the per-step KL has the closed form `||mu_theta - mu_ref||^2 / (2 sigma_t^2)` (standard Gaussian KL; **derivation from the sourced equal-variance Gaussian structure**). With eps-prediction and DiffCon's Eq. 13 mean `mu = (x_t - beta_t/sqrt(alpha_t(1-abar_t)) * eps)/sqrt(alpha_t)` (https://arxiv.org/html/2603.06981), this becomes `const(t) * mean_pixels (eps_theta - eps_ref)^2` — i.e., one extra no-grad UNet forward per (sample, step) against a frozen reference copy, then a weighted squared-difference loss. DPOK uses weights alpha=10 (reward) and beta=0.01 (KL) (https://arxiv.org/html/2305.16381v3, App. B "Online RL training").
DiffCon generalizes both: DDPO is recovered "when tau=0" (no regularization) and DPOK's gradient "close to ours but different in the regularization term" (https://arxiv.org/html/2603.06981, Sec. 3.2.1).

**Implication for us (reasoning):** implement the loss DDPO-style (REINFORCE or clipped-IS, no KL term), but (a) log the per-step reference-KL (DPOK Eq. 8 term) as a first-class metric, and (b) budget for early stopping, since the paper itself treats early stopping as the operative regularizer (App. A). A small DPOK-style KL loss is the principled fallback if early stopping proves too blunt.

---

## 2. Published hyperparameters

### 2.1 Paper (SD 1.4, UNet-only finetuning, text encoder + autoencoder frozen; https://arxiv.org/html/2305.13301v4, App. D)

| Item | DDPO_IS | DDPO_SF |
|---|---|---|
| Denoising steps during RL (T) | 50 | 50 |
| CFG weight during RL | 5.0 | 5.0 |
| Samples collected per iteration | 256 | 256 |
| Minibatches / gradient updates per iteration | 4 (batch 64) | 1 (batch 256) |
| Optimizer | AdamW, lr 1e-5, wd 1e-4, betas 0.9/0.999, eps 1e-8 | same |
| Grad clip norm | 1.0 | 1.0 |
| PPO clip range | 1e-4 | n/a |
| KL coefficient | none (App. C) | none |
| Early stopping | manual, last checkpoint before deterioration (App. A) | same |

- "Gradients are always accumulated across all denoising timesteps for a single sample" (App. D.1).
- Prompt protocol: prompts sampled uniformly from a pool per task (398 ImageNet animals / 45 common animals; Sec. 6.1), a fresh random prompt per image via `prompt_fn` called once per sample in a batch (scripts/train.py). There is **no "K samples per prompt" scheme** — per-prompt baselines come from the running buffer across iterations (App. D.3 + config). The paper reports DDPO experiments took ~4 hours per 50k samples on a v4-64 TPU pod (App. D.4).
- Aesthetic-reward example: base 5.95 -> DDPO 6.63 LAION aesthetic at 20k reward queries (App. B table).

### 2.2 TRL DDPOTrainer defaults, tag v0.7.11 (https://github.com/huggingface/trl/blob/v0.7.11/trl/trainer/ddpo_config.py)

`num_epochs=100` (each "epoch" = one sample-then-train round), `save_freq=1` epoch, `num_checkpoint_limit=5`, `mixed_precision='fp16'`, `sample_num_steps=50`, `sample_eta=1.0`, `sample_guidance_scale=5.0`, `sample_batch_size=1`, `sample_num_batches_per_epoch=2`, `train_batch_size=1`, `train_learning_rate=3e-4`, `train_adam_weight_decay=1e-4`, `train_gradient_accumulation_steps=1`, `train_max_grad_norm=1.0`, `train_num_inner_epochs=1`, `train_cfg=True`, `train_adv_clip_max=5`, `train_clip_range=1e-4`, `train_timestep_fraction=1.0`, `per_prompt_stat_tracking=False` (buffer 16 / min 16).

Gradient-accumulation mechanics: the trainer multiplies `train_gradient_accumulation_steps * num_train_timesteps` so that one optimizer step happens per accumulation-group of *samples* after iterating all trained timesteps (comment in https://github.com/huggingface/trl/blob/v0.7.11/trl/trainer/ddpo_trainer.py).

The official repo config (https://github.com/kvablack/ddpo-pytorch/blob/main/config/base.py) matches, except `save_freq=20` and LoRA-on by default with the note "with LoRA, fp16, and batch size 1, finetuning Stable Diffusion should take about 10GB of GPU memory".

### 2.3 TRL blog "Lessons learned" (https://huggingface.co/blog/trl-ddpo)

1. Small training-prompt sets generalize to unseen prompts (verified for the aesthetic objective).
2. Increasing/varying the training prompt set slows convergence "for barely noticeable learned general behavior".
3. Non-LoRA produces more intricate images but "getting the right hyperparameters for a stable non-LoRA run is significantly more challenging".
4. For non-LoRA: **lr ~1e-5** (not the 3e-4 default) and `mixed_precision=None` (fp32). The paper likewise used lr=1e-5 for full finetuning and only raised it to 3e-4 for LoRA (App. C).

### 2.4 "Fewer steps + temperature" — what is actually sourced

- Step-reduction knob: `train.timestep_fraction` — "if set to less than 1.0, the model will be trained on a subset of the timesteps for each sample. This will speed up training but reduce the accuracy of policy gradient estimates" (https://github.com/kvablack/ddpo-pytorch/blob/main/config/base.py). Default 1.0; paper experiments train all steps.
- Sampling-step count during RL is 50 in the paper and TRL default — *not* reduced relative to inference in the published setups (sources above). Whether training with fewer rollout steps transfers to evaluation at a different step count is **UNVERIFIED** (thin sources; see Sec. 9).
- "Temperature" is `eta`: it scales the injected noise (0=deterministic). The published method keeps `eta=1.0` (sourced above). Running RL at eta<1 is mathematically valid (the Gaussian remains) but is not the published configuration — **UNVERIFIED**.

---

## 3. Sampling/training mismatch: stochastic rollouts vs our deterministic DDIM+CFG inference

### 3.1 Fine-tune on stochastic steps, evaluate with DDIM

- The stochastic sampler *is* the policy: log-probs (hence the whole policy-gradient machinery) are only defined for eta>0 (Sec. 1.2; DPOK's "stochastic policy for online exploration" footnote, https://arxiv.org/html/2305.16381v3 Sec. 4.1). With eta=0 the per-step Gaussian collapses to a Dirac and `log_prob` is undefined (division by std_dev_t=0 in https://github.com/huggingface/trl/blob/v0.7.11/trl/models/modeling_sd_base.py).
- Both DDPO and DPOK publish results evaluating the *same eps-network* with their standard sampler; neither reports a stochastic-train / deterministic-eval mismatch study. **No direct source found. UNVERIFIED.**
- What we *can* say from sourced facts: the trained quantity is `mu_theta(x_t,t,c)` at the timesteps visited by the *stochastic* chain; DDIM at 32 steps visits the same `abar` grid but follows a different trajectory distribution (eta=0 vs eta=1 noise allocation). Policy improvement is asserted on the stochastic chain; DDIM outputs change when the chain becomes deterministic — the effect on pixel scoring is exactly what the toy validation in Sec. 8 must measure (reasoning, from Sec. 1.2).
- eta=1 ancestral noise at 16x16 pixel scale adds visible per-pixel jitter into rollouts; our reward must be evaluated on final `x_0` only (both papers reward the terminal image only — MDP definitions above), so mid-chain noise does not corrupt the score, but it does act as exploration noise on the trajectory (reasoning from sourced MDP).

### 3.2 CFG during RL rollouts and training

This is the one mismatch the DDPO authors studied directly, and their answer is strong (https://arxiv.org/html/2305.13301v4, App. E.1 "CFG Training"):

- "For reinforcement learning, it does not make sense to train on the unconditional objective since the reward may depend on the context. However, we found that when only training on the conditional objective, performance rapidly deteriorated after the first round of finetuning... the guidance weight [becomes] miscalibrated each time the model is updated... Our solution was to choose a fixed guidance weight and use the guided eps-prediction during training as well as sampling." They show it "becomes essential for subsequent rounds" of interleaved sampling/training.
- Consequently: **rollout with CFG at the fixed final inference weight, recompute the logprob mean through the same guided eps-prediction, and update only the conditional branch** (both TRL and the official repo do exactly this: `train_cfg=True` reuses `sample_guidance_scale` to guide the *training* forward pass — ddpo_trainer.py `calculate_loss`; scripts/train.py). Our 10% context dropout already gives us the unconditional branch needed for this.
- Practical consequence for us (reasoning): keep CFG scale *frozen for the entire RL run* at exactly the deployment scale; changing it later re-introduces the miscalibration the paper observed. During training each denoise step costs 2 forward passes (cond+uncond), as in the TRL code.

### 3.3 Reducing steps for RL rollouts

- Sourced knobs: `timestep_fraction` (subset of trained timesteps; "reduce[s] the accuracy of policy gradient estimates") and `sample_num_steps` (rollout grid). Paper/defaults: T=50 rollout, fraction=1.0.
- Note a subtlety the sources force us to handle: `_get_variance` uses `beta_t = 1 - abar_t/abar_{t-1}` computed on the **sub-sampled** grid (diffusers scheduling_ddim.py `_get_variance` / modeling_sd_base.py), so a 32-step rollout has much larger sigma_t per step than the 1000-step training chain. The logprob formula already accounts for this (it is self-consistent within the rollout), but per-step PPO ratios at 32 steps are noisier than the paper's 50 steps only mildly; 32 vs 50 is within the published neighborhood (reasoning).
- Practitioner reports specific to step-count reduction in RL rollouts: none found beyond the config comment above — **thin source; UNVERIFIED** (see Sec. 9).
- HRF offers a related, sourced alternative: "not every denoising step needs to be fine-tuned to align DMs to downstream tasks"; they train a *window of timesteps* progressively to preserve diversity (https://arxiv.org/html/2410.08315v1, Abstract + Sec. 1). This is a principled way to both cut cost and fight collapse; a poor-man's version is `timestep_fraction < 1.0` (which randomizes *which* steps are trained; ddpo_config.py).

---

## 4. Reward hacking and instability reports (symptoms -> fixes)

Sourced failure catalog:

1. **Deterioration to noise (semantic content loss).** DDPO App. A: optimizing incompressibility, "the model eventually stops producing semantically meaningful content, degenerating into high-frequency noise"; they show samples at iterations 0->69. Fix used: manual early stopping (App. A).
2. **Reward-model exploitation / typographic attack.** DDPO App. A: with a LLaVA counting reward, the model "exploited deficiencies in the VLM by instead generating text loosely resembling the specified number... 'sixx ttutttas' above a picture of eight turtles". Lesson: any learned scorer (our CLIP-cosine component) is attackable; deterministic components (our palette/connectivity terms) are safer but gameable too (e.g., degenerate blobs maximizing "fill ratio" — reasoning).
3. **Overoptimization speed.** DDPO App. C: with ImageReward on DPOK prompts, "significant overoptimization does begin to happen within 25k reward queries for one of the prompts" (measured by a drop in the *held-out* LAION aesthetic score while the trained reward keeps rising). Symptom signature = **train reward up, independent quality metric down** (same signature as "reward spike then FID collapse").
4. **Mode collapse / diversity loss.** HRF: DDPO fine-tuned on LAION aesthetic "sacrifices sample diversity: the images look the same"; DDPO samples cluster tightly in CLIP embedding space (CelebA-HQ, 1000 samples, aesthetic 5.58 vs 5.11). Fixes proposed: hierarchical (windowed-timestep) RL + sliding-window parameter regularization on top of clipping (https://arxiv.org/html/2410.08315v1, Abstract, Sec. 1).
5. **KL is not a magic fix.** DDPO App. A cites Gao et al. 2022: "existing solutions, including KL-regularization, may be empirically equivalent to early stopping". DPOK's counter-position: KL regularization is what lets it beat SFT on both alignment and quality (https://arxiv.org/abs/2305.16381 abstract; App. B uses beta=0.01). DiffCon frames unregularized DDPO (tau=0) as the risky corner and argues divergence-regularized updates preserve "stability and sample quality" (https://arxiv.org/html/2603.06981, Sec. 1/3.2).
6. **CFG-miscalibration deterioration** after the first finetuning round when training only the conditional branch (DDPO App. E.1; fix = CFG training).
7. **Precision/instability, practitioner-reported (TRL issues):**
   - Non-LoRA fp16 crashes with `ValueError: Attempting to unscale FP16 gradients` (https://github.com/huggingface/trl/issues/1330) — consistent with the blog's advice to use fp32 (`mixed_precision=None`) for full finetuning; for us bf16 autocast + fp32 master weights is the analogous fix (reasoning).
   - "Rewards almost constant throughout training" with a custom bounded [0,1] reward, reward fluctuating without improvement; closed without diagnosis (https://github.com/huggingface/trl/issues/2086). Symptom to watch: advantage normalization can hide tiny reward variance — check *raw* reward spread per prompt before trusting RL.
   - Checkpoint save/reload broken repeatedly for LoRA checkpoints (missing/unexpected keys): https://github.com/huggingface/trl/issues/1404, https://github.com/huggingface/trl/issues/1775, https://github.com/huggingface/trl/issues/2505. Training stuck after a few steps on multi-GPU: https://github.com/huggingface/trl/issues/1270.
   - **Maintenance status:** TRL removed DDPOTrainer/example "because usage was very low"; maintainer recommends "an old version of TRL that contains DDPO (TRL 0.22), or even better, creating your own repository with the implementation taken from TRL to maintain it" (https://github.com/huggingface/trl/issues/4167#issuecomment-3353472668). This independently validates the project decision to write plain-PyTorch DDPO ourselves.
8. **Reproduction friction predates TRL:** the TRL tracking issue (https://github.com/huggingface/trl/issues/505) links a community "attempt to reproduce the paper" and a community single-file repro, implying the original recipe needed iteration to land; the TRL blog likewise calls non-LoRA stability "significantly more challenging" (https://huggingface.co/blog/trl-ddpo).
9. **Entropy collapse:** no source in this session uses the term "entropy collapse" for DDPO specifically — **UNVERIFIED label**; the closest sourced phenomena are the diversity collapse in (4) and the noise degeneration in (1). Practical proxies for a Gaussian policy at fixed sigma: per-step |ratio-1|, clipfrac, rising |logp| drift vs reference, shrinking pixel-value entropy of x_0 outputs (reasoning; TRL logs `approx_kl` and `clipfrac`, ddpo_trainer.py).

---

## 5. Plain-PyTorch pseudocode adapted to our trainer

Single file, reusing the existing 16x16 UNet, cosine+shift betas, CLIP conditioning path, CFG dropout and AdamW/bf16 stack. Structure follows ddpo-pytorch `scripts/train.py` (sourced above); translation decisions are labeled.

```python
# ---- constants (paper/TRL defaults translated; see Sec. 2) ----
T_roll    = 32            # our inference grid; paper used 50 on SD (App D.5)
ETA       = 1.0           # stochastic ancestral-equivalent; 0 is illegal (logprob undefined)
CFG_W     = CFG_INFERENCE # FROZEN for the whole run (App E.1)
CLIP_R    = 1e-4          # calibrated to per-pixel-mean logprob (do NOT reuse if you switch to sum logprob)
ADV_CLIP  = 5.0
LR        = 1e-5          # full finetune (App C / blog lesson 4)
WARM_BETA = None          # no KL term in published DDPO; optional DPOK beta ~1e-2 if early-stopping insufficient
N_IMG     = 256           # samples per update (paper); start smaller (see Sec. 8)
N_PROMPTS = 16            # distinct prompts per update; N_IMG/N_PROMPTS images share a prompt for a dense per-prompt buffer  [reasoning: buffer min_count=16 needs repeats]
EMA_DECAY = None_or_0.999 # UNVERIFIED whether EMA should drive RL; see notes below

ref  = deepcopy(unet).eval().requires_grad_(False)   # only needed if KL term enabled

# ---- per-update loop ----
def update(prompts):                                  # prompts: list of (caption, cond_features...)
    traj, images = [], []
    unet.eval()
    for batch in batches(prompts, N_IMG):             # ---- ROLLOUT (no grad) ----
        feats = clip_encode(batch)                    # live CLIP features (pooled+seq+mask), same as training
        x = randn_like(...)                           # x_T
        for t in grid32:                              # t: 1000-step indices of the 32-step sub-grid
            eps_c  = unet(x, t, feats)                                # bf16 autocast
            eps_u  = unet(x, t, uncond_feats)                         # CFG via our 10%-dropout null conditioning
            eps    = eps_u + CFG_W * (eps_c - eps_u)                  # guided eps (Eq. 3, App E.1)
            mean   = step_mean(x, eps, t)                             # Sec 1.2 formula (our abar grid)
            sigma  = step_sigma(t)                                    # eta*sqrt((1-abar_prev)/(1-abar)*beta_sub)
            x_prev = mean + sigma * randn_like(x)
            logp   = gauss_logprob(x_prev, mean, sigma).mean(dims=(1,)) # per-pixel mean (TRL convention)
            traj.append(dict(x=x, t=t, x_prev=x_prev, logp=logp))     # store mean implicitly
            x = x_prev
        images.append(x)                              # x_0 (post-hoc x0-clip convention!)
    rewards = score(images, batch)                    # Sec 5.1
    adv     = per_prompt_normalize(rewards)           # running per-prompt mean/std, buffer 16, min 16,
                                                      # fallback to batch stats (paper App D.3; tracker sources)
    # ---- TRAIN (grad) ----
    unet.train()
    perm_t = [randperm(T_roll) for _ in samples]      # independent per-sample timestep shuffle (ddpo_trainer.py)
    for i, s in enumerate(minibatches(samples, grad_accum=N_IMG//train_bs)):
        for j in selected_steps(perm_t):              # all steps if train_timestep_fraction==1.0
            b = s[j]                                  # (x_t, t, x_prev, old_logp, adv)
            with autocast('cuda', dtype=torch.bfloat16):
                eps    = guided_eps_checkpointed(b.x, b.t, b.feats)  # 2 forwards under checkpoint
                mean   = step_mean(b.x, eps, b.t)
                logp   = gauss_logprob(b.x_prev, mean, step_sigma(b.t)).mean(dims=(1,))
                ratio  = exp(logp - b.old_logp)
                a      = clamp(b.adv, -ADV_CLIP, ADV_CLIP)
                loss   = maximum(-a*ratio, -a*clamp(ratio, 1-CLIP_R, 1+CLIP_R)).mean()
                if KL_BETA: loss += KL_BETA * gauss_kl_to_ref(b, mean)  # see below
            scale(loss).backward()
        gn = clip_grad_norm_(unet.parameters(), 1.0)  # logged; grad clip norm 1.0 = paper App D.5
        opt.step(); opt.zero_grad(set_to_none=True); opt_update_fp32_masters()
        ema_update(ema_unet) if EMA_DECAY else None
        log_run_log(reward_mean, reward_std, kl_ref, approx_kl_old, clipfrac, gn, lr)
    unet.eval()
```

### 5.1 Reward scoring (final images only — MDP sources Sec. 1.1)

`score(img16, caption) = w1*palette + w2*connectivity + w3*bg_outline + w4*fill + w5*symmetry + w6*CLIPcos(clip_image(img), clip_text(caption))`. All terms deterministic and cheap; CLIP scoring batches on-GPU. Score the *same tensor* the sampler produced (apply the same x0-clip / denormalization used at inference; mismatch here silently shifts the reward — reasoning). Keep raw (un-normalized) reward logging for hacking forensics (issue #2086 symptom).

### 5.2 Per-step Gaussian logprob with grad — memory strategy (16x16, 14M, 32GB)

- Trajectory storage: 33 states x (3x16x16) fp32 = ~25 KB/sample + 32 logprobs + 32 timesteps + cached CLIP features (~few KB/token). 256 samples ≈ **6 MB + features — negligible; keep everything on GPU** (ARITHMETIC from tensor sizes).
- The grad pass is one (checkpointed) 2-forward CFG UNet call + backward per (sample, step). Only the final denoise block stays resident under `torch.utils.checkpoint`; backward through 14M params at 16x16 activations is tiny. Peak memory = weights fp32 (56 MB) + AdamW state (112 MB) + grads (56 MB) + activations of one micro-step + the 56 MB frozen `ref` copy if KL enabled — **well under 32 GB even for batch 256** (ARITHMETIC; consistent with the repo claim that full-model DDPO fits "about 10GB" with LoRA/bs1 on SD, which is ~50x bigger — config/base.py comment).
- Micro-batching: since samples are independent, accumulate grads over the whole 256-sample batch with grad accumulation before each optimizer step (paper App. D.1: "gradients are always accumulated across all denoising timesteps for a single sample"; 1 update per 256 samples for SF, 4 for IS).

### 5.3 REINFORCE vs IS, baselines

Start with DDPO_SF (plain REINFORCE + per-prompt advantage normalization + grad clip; one update per rollout batch, i.e. `train_num_inner_epochs=1`, IS ratio ≈ 1 trivially). Only add the 1e-4-clip IS machinery if sample efficiency becomes the bottleneck (paper finds IS slightly better, "likely due to the increased number of optimization steps" — Sec. 6.1; but the tiny clip is easy to mis-tune; reasoning). If IS: `ratio=exp(logp - old_logp)`, PPO max-obj, adv clip ±5 (sourced).

### 5.4 KL term vs frozen reference (only if enabled)

`kl_step = mean_pixels (eps_theta - eps_ref.detach())^2 * (beta_sub^2 / (alpha_t*(1-abar_t)) / (2*sigma_t^2))` — the closed form derived in Sec. 1.5 from DPOK Eq. 7-8 + DiffCon Eq. 13. `eps_ref` via one no-grad forward (or cached from the rollout if `ref == old policy`). Weight ~1e-2 (DPOK App. B). Also always log, even with weight 0 (DDPO App. A rationale: early stopping needs an independent deterioration signal).

### 5.5 EMA handling (our-specific; **UNVERIFIED** — no source discusses EMA under DDPO)

Options: (a) RL the raw weights and use EMA for eval only (safest default given we validate checkpoints by eval anyway); (b) keep EMA off during RL and resume it after. Rationale: RL updates are few and the PPO clip keeps each step small; an EMA lag of ~1000 steps would fight the on-policy requirement (PPO/DDPO assumes rollout policy ≈ updated policy; the clip ratio is only exact for the current weights — reasoning from sourced clip mechanics). Log both weights' eval scores; decide on the toy run. **No source: mark UNVERIFIED.**

### 5.6 run_log.jsonl per-update events

Mirror TRL's logged set (ddpo_trainer.py logs `reward, reward_mean, reward_std` per epoch and `approx_kl, clipfrac, loss` per optimizer step) plus grad norm (they clip at 1.0; we log the returned norm) and per-step KL to reference. Recommended event per update: `{update, t_wall, reward_mean, reward_std, reward_min, reward_max, raw_reward_spread_per_prompt, adv_mean, approx_kl_old, clipfrac, kl_ref_mean, grad_norm, lr, heldout_pixel_score, heldout_clip, heldout_entropy_bits_per_px, diversity_proxy (pairwise pixel-hamming or CLIP-spread across fixed-seed samples), eval_ddim_reward}`. The fixed-seed eval set + diversity proxy + independent held-out quality metric are what operationalize "last checkpoint before deterioration" early stopping (DDPO App. A) and mode-collapse detection (HRF Fig. 1).

### 5.7 Checkpoint cadence

Both implementations checkpoint per outer epoch (TRL `save_freq=1` epoch, repo `save_freq=20`, `num_checkpoint_limit=5`) and the paper selects a checkpoint manually by deterioration (App. A). For us: save **every update** while toy, every epoch on real (matches existing cadence), keep last N=5 + "best-by-heldout-metric" forever; the RL run may need stopping after a handful of updates (paper's deterioration examples happen within tens of rounds — Fig. 7 iteration indices). Keep a frozen copy of the pre-RL weights (that is the reference/KL anchor too).

---

## 6. Feasibility estimate at our scale (**ARITHMETIC throughout, not sourced fact**)

Assumptions labeled A; all arithmetic from them, not sourced fact.

- A1: training step rate 9400 img/s = one fwd+bwd per image at 16x16, batch large, bf16, single 32GB card (given project measurement).
- A2: forward-only ≈ 1.8x the fwd+bwd rate (typical 2:1 fwd/bwd cost split minus optimizer/memory traffic; estimate).
- A3: CFG doubles forwards (rollout and training-logprob recomputation; sourced pattern from Sec. 3.2).

Rollout (per image): 32 steps x 2 (CFG) = 64 forwards => at A2: 64/(9400*1.8) ≈ **3.8 ms/image; ~265 img/s**. One update of 256 samples: **~1.0 s** rollout.

Training recompute: 256 samples x 32 steps x (2 fwd + 1 bwd) ≈ 256*32 * (2/16920 + 1/9400)... simpler: cost per step ≈ (2 fwd + 1 bwd)/(1 fwd + 1 bwd) ≈ 1.5 training-steps => 8192 x 1.5 / 9400 ≈ **1.3 s** per epoch pass (checkpointing overhead not counted; add ~30% => ~1.7 s). Optional KL: +8192 no-grad forwards ≈ +0.5 s.

Per-update total ≈ **3 s + reward scoring** (CLIP ViT-B/32 on 256x16x16 upscaled or native: <0.3 s batched; pixel heuristics ~ms) ≈ **~3.5 s/update ≈ ~1000 updates/night**.
- The paper's aesthetic DDPO improvement (5.95->6.63) took ~20k reward queries = ~80 IS-updates at 256 samples (20k/256=78) — ARITHMETIC from App. C/B. At 3.5 s/update that is **~5 minutes of compute-equivalent** on our hardware (before our slower per-sample-step overheads); even 100x pessimistic is hours. **Conclusion (est.): rollout cost is not the bottleneck at this scale — DDPO is computationally trivial for us; reward validity and stability are the risks.**
- KL reference copy memory +56 MB fp32: fine (A1 hardware).

## 7. Decision: DDPO vs RAFT-style fine-tuning

Sourced comparison points:

- RAFT ≈ the paper's **RWR_sparse** family (rejection-sample by reward percentile p, then SFT on survivors — paper App. D.2 defines w_sparse via percentile threshold; DPOK's SFT comparison uses the same "supervised on high-reward samples" pattern).
- DDPO paper Fig. 4: "DDPO shows a clear advantage over RWR on all tasks" (reward-vs-queries curves; compressibility, incompressibility, aesthetics); interleaving helps RWR "up to a point" but "RWR is still unable to match the asymptotic performance of DDPO at any level of interleaving" (App. E.2). **If DDPO's curves are correct for our reward, RL wins on sample efficiency at the ceiling.**
- Counterpoint: DRaFT (differentiable-reward backprop through the sampler) "outperform[s] reinforcement learning-based approaches" on its rewards (https://arxiv.org/abs/2309.17400 abstract, ICLR 2024) — our CLIP-cosine component is differentiable, and pixel-space 16x16 makes full-chain backprop (DRaFT) unusually cheap; if the CLIP term matters, DRaFT(-K) is a serious alternative **not** available in the SD latent setting cheaply.
- DiffCon's LS-MDP analysis gives KL(RWL vs DPOK/PPO) comparisons; in their Kullback-Leibler case the regularized reward-weighted loss has a "minimizer-preservation guarantee", while PPO-style needs tuned regularization (https://arxiv.org/html/2603.06981, Sec. 3.2.2 + abstract) — i.e., theory leans toward regularized RWL/RAFT if we care about staying near the pretrained distribution.

Concrete criteria (reasoning anchored to the sourced results above):

1. **Reward ordering noise or ties**: RAFT is nearly immune to gradient-level noise but cannot exploit a nearly-continuous reward; our reward is deterministic and continuous => both viable.
2. **Reward easily hacked by rejection sampling?**: RAFT can only move toward high-reward modes the base model already produces (like RWR single-round, App. E.2); if base-model pass rate for "good sprite" prompts is already high, RAFT converges fast and DDPO's extra machinery buys little. **Measure first**: fraction of rollouts passing palette/silhouette gates (validation plan Sec. 8).
3. **Optimization pressure**: if RAFT plateaus below target (common when high-reward regions are low-probability), DDPO's per-step policy gradient provides the extra push (Fig. 4 evidence).
4. **Compute regime**: our DDPO rollout cost is minutes-scale (Sec. 6 ARITHMETIC) — the usual "RL is too expensive at this scale" objection does **not** apply here; DDPO's remaining cost is stability babysitting.
5. **Differentiable CLIP term**: if aesthetic/alignment weight dominates, test DRaFT-K as a third option (sourced as outperforming RL for differentiable rewards).
Recommended posture: run RAFT (rejection-sampling SFT on top-k sprites) as the baseline first — it reuses the existing trainer untouched — and only escalate to DDPO when the RAFT curve plateaus below target or the base model cannot sample the reward region at all.

## 8. Validation plan on a toy setup (before touching the real trainer)

1. Toy model: tiny conv/UNet (<2M params) pixel-space DDPM (same cosine+shift betas code path) on a synthetic 16x16 sprite distribution (e.g., procedurally generated symmetric animals) with the real reward wired to ground-truth properties.
2. Verify logprob correctness first (no RL): sample with ETA=1.0, recompute stored per-step logprobs with a fresh forward of the frozen model; max |logp_rollout - logp_recompute| must be ~0 (bf16 tolerance aside). Then verify PPO ratio ≈ 1 at the first minibatch (old==theta).
3. Sanity gradient: one update, confirm reward-weighted direction: entropy of outputs should not move >eps on one update (clip range sanity).
4. Signal test (24h budget): reward = +1 for "symmetric sprite", run 100 updates x 128 samples on toy; expect reward curve up with the *deterministic* checker; monitor `diversity_proxy` + fixed-seed gallery per 5 updates (HRF-style collapse watch); stop on first heldout-quality drop (App. A protocol).
5. Mismatch probe (this is the project's key UNVERIFIED risk): evaluate the toy checkpoint under (a) eta=1 stochastic 32-step, (b) deterministic DDIM 32-step at inference CFG, (c) DDIM 32 with eta=1 (deterministic mean path) and (d) DDIM 16/64-step; compare reward + visual grid. Decide acceptance threshold (e.g., DDIM-eval reward ≥ 95% of stochastic-eval reward) before any real-model run.
6. RAFT control on the same toy + reward: rejection-sample 4096, keep top-10%, SFT until convergence; this calibrates the escalation criterion from Sec. 7.
7. Only then port the validated single-file trainer to the real 14M CLIP-conditioned model with the same logging.

## 9. Open questions / thin sources

1. **Stochastic-train -> deterministic-DDIM-eval transfer**: no paper/issue found that measures this directly (searched this session). Our Sec. 8 step 5 substitutes measurement for literature. UNVERIFIED.
2. **eta<1.0 rollouts** (partial stochasticity as a temperature knob): legal per the logprob formula, undocumented in results. UNVERIFIED.
3. **Rollout steps < 50 for RL training** (esp. matching inference steps): only the `timestep_fraction` warning is sourced; no ablation found. UNVERIFIED.
4. **EMA under RL**: zero sources. UNVERIFIED (Sec. 5.5).
5. **Per-pixel-mean vs sum logprob convention**: the tiny 1e-4 clip is tied to the mean convention; no source states what happens with sum-logprobs (we derive the mismatch). Must be settled in toy tests.
6. **DDPO for pixel-art/palette/spatial-logic rewards**: no practitioner reports found; nearest analogs are the typographic-attack and noise-degeneration cases (App. A). Our pixel gate rewards are deterministic — expected safer, unverified.
7. **Entropy-collapse metric definition for Gaussian fixed-sigma policies**: no standard in retrieved sources; we proposed proxies (Sec. 5.6). UNVERIFIED proxies.
8. **DDPO paper's exact prompt-count per iteration** (how many distinct prompts among the 256): the repo samples one prompt per sample (`prompt_fn()` per item); the paper doesn't pin distinct-prompt counts; per-prompt baselines accumulate across iterations. Our N_PROMPTS=16 choice is reasoning, not sourced.
9. **Value-function / step-level credit assignment** (per-step advantage instead of terminal-only): HRF's timestep windowing is the closest sourced improvement; GRPO-style group advantages for diffusion exist in the literature but were not retrieved/verified this session — flag for follow-up.
10. DiffCon's concrete failure statistics for DDPO without regularization were not numerically extracted this session (their tables emphasize their own methods' win rates; the critique is stated in Sec. 3.2.1 "DDPO considers the unregularized setting"). If a number-based citation is needed, re-fetch their Appendix D ablations (tau_KL for PPO).

## Source list (all fetched 2026-12-02)

1. Black et al., "Training Diffusion Models with Reinforcement Learning" (DDPO), arXiv 2305.13301v4 — abstract https://arxiv.org/abs/2305.13301 ; sections read: 3.1, 4.3, 6, 6.1, App. A, C, D, E — https://arxiv.org/html/2305.13301v4
2. Fan et al., "DPOK: Reinforcement Learning for Fine-tuning Text-to-Image Diffusion Models", arXiv 2305.16381v3 — https://arxiv.org/abs/2305.16381 ; sections: 4.1 (Eqs. 4-9, Alg. 1), 5.1, App. B — https://arxiv.org/html/2305.16381v3
3. TRL v0.7.11 DDPOTrainer — https://github.com/huggingface/trl/blob/v0.7.11/trl/trainer/ddpo_trainer.py
4. TRL v0.7.11 DDPOConfig defaults — https://github.com/huggingface/trl/blob/v0.7.11/trl/trainer/ddpo_config.py
5. TRL v0.7.11 DDPO pipeline + `scheduler_step` logprob — https://github.com/huggingface/trl/blob/v0.7.11/trl/models/modeling_sd_base.py
6. kvablack/ddpo-pytorch — https://github.com/kvablack/ddpo-pytorch ; scripts/train.py https://github.com/kvablack/ddpo-pytorch/blob/main/scripts/train.py ; config/base.py https://github.com/kvablack/ddpo-pytorch/blob/main/config/base.py
7. HF blog "Finetune Stable Diffusion Models with DDPO via TRL" — https://huggingface.co/blog/trl-ddpo
8. diffusers DDIM scheduler (variance/eta math) — https://github.com/huggingface/diffusers/blob/v0.25.0/src/diffusers/schedulers/scheduling_ddim.py
9. "Diffusion Controller" (DiffCon, LS-MDP) — https://arxiv.org/html/2603.06981 (AISTATS version: https://proceedings.mlr.press/v306/yang26bk.html)
10. Barceló et al., "Avoiding mode collapse in diffusion models fine-tuned with reinforcement learning" (HRF) — https://arxiv.org/abs/2410.08315 , https://arxiv.org/html/2410.08315v1
11. Clark et al., "Directly Fine-Tuning Diffusion Models on Differentiable Rewards" (DRaFT) — https://arxiv.org/abs/2309.17400
12. TRL issues: #4167 (DDPO removed; vendor it) https://github.com/huggingface/trl/issues/4167 ; #2086 (reward flat) https://github.com/huggingface/trl/issues/2086 ; #1330 (non-LoRA fp16 crash) https://github.com/huggingface/trl/issues/1330 ; #1404 / #1775 / #2505 (checkpoint save/load bugs) https://github.com/huggingface/trl/issues/1404 https://github.com/huggingface/trl/issues/1775 https://github.com/huggingface/trl/issues/2505 ; #1270 (multi-GPU hang) https://github.com/huggingface/trl/issues/1270 ; #505 (DDPO integration tracking) https://github.com/huggingface/trl/issues/505
13. TRL DDPO docs page (interface contract only) — https://huggingface.co/docs/trl/v0.7.1/en/ddpo_trainer ; diffusers DDPO recipe page — https://huggingface.co/docs/diffusers/en/training/ddpo
