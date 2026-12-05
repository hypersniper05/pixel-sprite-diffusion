# RAFT (Reward rAnked FineTuning) for our pixel diffusion model — implementation reference

Status: research doc, 2026-12-02. Timeline tree-0d9df27836b38de9 / task rl-research-raft.

Methodology note (project rule): every algorithm/hyperparameter claim below is taken from a
source fetched in this research session, cited inline with URL. Project-convention claims are
cited to our own files (`scripts/*.py`). Anything not verifiable from a fetched source is
marked **UNVERIFIED**. Pretrained knowledge was used only to decide what to search.

Target model (project context, from [scripts/31_train.py](</absolute/path>) — see
[31_train.py](<../../scripts/31_train.py)) :
pixel-space DDPM, 16x16 RGB, eps-prediction, cosine betas 1000 + logSNR shift 2.77, cross-attn
U-Net on live CLIP `openai/clip-vit-base-patch32` features (pooled + sequence), 10% context
dropout for CFG, EMA 0.999, AdamW (wd 0.01), bf16 autocast, batch 2048, ckpt per epoch with
`model_cfg` + `logsnr_shift` + opt + EMA inside, `run_log.jsonl` event log, DDIM sampler
(`14_train_crossattn.ddim_sample_ctx`, 32 steps, CFG ~2.0–2.5), palette snap via
`data/palette_full.pt` ([24_palette.py](<../../scripts/24_palette.py>)).

---

## 1. Canonical RAFT

Source: Dong et al., *RAFT: Reward rAnked FineTuning for Generative Foundation Model
Alignment*, TMLR 2023, [arXiv:2304.06767v4](https://arxiv.org/abs/2304.06767)
(full text: [HTML v4](https://arxiv.org/html/2304.06767v4)).

Objective the paper optimizes (their Eq. 3): `max_theta  E_{y~pi_theta(.|x)} [ r(y) ]`, i.e.
reward maximization with a **reward-tilted distribution** `p*(y|x) ∝ pi_base(y|x) exp(r(y)/beta)`
as the ideal target (Eq. 4 region of §3.1). An explicit `KL(pi_theta || pi_base)` penalty appears
in this formulation, but the paper notes evaluating that KL "would require the knowledge of
token-level log probabilities" — which is exactly what is intractable for diffusion models.

The shipped algorithm (their Algorithm 1, §3.2) has **no explicit KL term and no reward
weights**: it is iterate-and-filter, on-policy:

```
for t = 1 .. T:                                   # T stages/rounds
    sample batch B_T of prompts from D
    for each prompt x: sample K responses from the CURRENT model p_theta_t   # batch b in their notation
    rank the K by reward r, keep the best (acceptance ratio 1/K)
    update theta by supervised fine-tuning (MLE/SFT loss) on the kept samples
```

Key points, verbatim from the paper:
- The SFT loss on winners is the *original training loss of the model family* ("the loss
  function L in Algorithm 1 depends on the structure of the generative model"). For diffusion
  that is the standard denoising objective — see §5 of the paper and §2 below.
- No KL leash is applied inside RAFT itself (the KL numbers in their Table 14, e.g.
  beta_KL in {0.01, 0.05, 0.1}, belong to the *PPO baseline*, not RAFT).
- The paper's intuition is best-of-K distillation: "RAFT aligned model is trained only on
  samples with the highest rewards ... akin to distilling an expert policy for the reward
  maximization task" (§4.1), and temperature during sampling interpolates SFT→best-of-K.
- RAFT-K_m notation: K samples per prompt, `m` update epochs per stage.

### Diffusion experiments in the original paper (§5, verified from the fetched full text)

- Base model Stable Diffusion v1.5, fine-tuned with **LoRA** (efficient fine-tuning), AdamW
  with fixed learning rate, rewards are CLIP score (OpenCLIP text-image) or the LAION CLIP
  aesthetic predictor.
- **Resolution-adaptation task** (restore SD-1.5's 256x256 ability): batch size b = 10 images
  sampled per iteration group, 100 iterations per stage, **lr 6e-6**, **acceptance ratio
  1/K = 0.05 (K = 20)**, prompts = CIFAR-10 labels. RAFT vs DDPO ([arXiv:2305.13301](https://arxiv.org/abs/2305.13301),
  id confirmed via [ORCID listing](https://orcid.org/0009-0006-5288-5826)): similar CLIP/aesthetic
  scores, **8.4 min vs 415 min on one A40 (~50x cheaper)**, because DDPO treats the reverse
  chain as an MDP while RAFT is a contextual bandit. In-domain aesthetic 4.63→6.14,
  out-of-domain 4.64→6.07 (Table 9).
- **Text-image alignment task** (512x512): b = 1, 800 iterations per stage, **lr 3e-6**,
  acceptance ratio 1/K = 0.05 (K = 20), reward = OpenCLIP score with the prompt.
- The paper explicitly says RAFT for diffusion can compute rewards only on the final image
  (the general-model view), and calls intermediate-state rewards "an open area of exploration"
  — which is exactly what GRAFT/P-GRAFT (§2) later did.

Official implementation: LMFlow ([github.com/OptimalScale/LMFlow](https://github.com/OptimalScale/LMFlow), repo verified live via GitHub API; RAFT paper Appendix C documents its usage).

Note for our project: HuggingFace **TRL's `RAFTTrainer` is gone** — the docs page
[https://huggingface.co/docs/trl/main/en/raft_trainer](https://huggingface.co/docs/trl/main/en/raft_trainer)
returns 404 (checked this session), and `trl/experimental/raft/raft_trainer.py` and
`trl/trainer/raft_trainer.py` return 404 on both `main`, `v0.11.0`, `v0.12.1` (checked via
raw.githubusercontent.com). Irrelevant to us anyway since we are plain PyTorch, but it means
TRL is not a reference implementation to read. Community knowledge base with a RAFT summary:
[abksunited/knowledge-base rejection-sampling-and-bon.md](https://huggingface.co/datasets/abksunited/knowledge-base/blob/main/topics/algorithms/rejection-sampling-and-bon.md).

---

## 2. Diffusion-specific variants and theory

### 2.1 GRAFT / P-GRAFT (the "KL-regularized interpretation" paper)

Source: Anil, Ul Haque, Kannen, Nagaraj, Shakkottai (Google DeepMind / GT / UT Austin),
*Fine-Tuning Diffusion Models via Intermediate Distribution Shaping*, ICLR 2026,
[arXiv:2510.02692](https://arxiv.org/abs/2510.02692)
([full HTML](https://arxiv.org/html/2510.02692v1), [ICLR page](https://openreview.net/forum?id=83EYtkPHxd),
[hyper.ai summary](https://beta.hyper.ai/cn/papers/iclr__2026__DYjyFDn8K7)). Predecessor
workshop version: *Rejection Sampling Based Fine Tuning Secretly Performs PPO*,
[OpenReview yQ2UivKlir](https://openreview.net/pdf?id=yQ2UivKlir). The ICLR 2026 accept list
confirms it: [ICLR 2026 accepted-papers page](https://www.paperdigest.org/pt/paper/2026/06/fine-tuning-diffusion-models-via-intermediate-distribution-shaping-iclr-2026.html).

Findings that matter to us (all from the fetched text):

1. **Unification.** Existing rejection-sampling fine-tuning variants — they name RSO, RAFT and
   best-of-N / "Reinforce-Rej" (reference numbers in the paper's §1; the standalone RSO paper's
   arXiv id is **UNVERIFIED** — two arXiv API title searches for "reward weighted regression" +
   diffusion did not surface it) — are unified as **GRAFT** (Generalized Rejection sAmpling
   Fine Tuning): a generalized rejection-sampling (GRS) acceptance function A(r, empirical CDF
   of r, x, empirical distribution) applied to M samples per prompt.
2. **Theory: GRAFT = implicit KL-regularized reward maximization = implicit PPO.** Lemma 3.2:
   the accepted-sample distribution solves `argmax_p E_p[r_hat(x)] - alpha * KL(p || p_bar)`
   where p_bar is the **reference (pre-trained) model** and `r_hat` is a *reshaped reward*
   (log of the expected acceptance probability). For Top-K out of M: `r_hat(x) = log P_k(R >=
   F_R^{-1}(1 - k/M) | x)`. Theorem 3.5: "GRAFT performs PPO with a reshaped reward r_hat and a
   marginal KL penalty." This is the answer to "what KL handling does diffusion RAFT have":
   **the acceptance rule itself is the KL leash** — selecting among M from p_bar provably keeps
   the trained distribution within a KL ball around the *reference*. This is why RAFT-style
   methods in diffusion get a marginal-KL guarantee without ever computing likelihoods
   (marginal likelihoods are intractable in diffusion; only conditional likelihoods along the
   denoising trajectory are available — GRAFT §3 "Implications for diffusion models").
3. **Mode collapse is a named failure even for RAFT.** GRAFT §6.2: "In case of binary rewards
   with a single optimal answer there can be mode collapse. To avoid it we filter duplicate
   samples during rejection sampling. This only leads to a minor reduction in the number of
   samples ... used for training." (They filter duplicates to avoid collapse; relevant to us —
   16x16 pixel sprites are a near-discrete space where duplicate winners are likely.)
4. **Algorithm (their Alg. 7, Appendix C) is off-policy and simple**: for N_S sampling rounds,
   draw M samples **from the reference p_bar only** (never from the trainable model), score,
   accept via GRS, append to dataset D; then train p_theta on D once with the standard
   diffusion loss. "Training and sampling using GRAFT is straightforward since standard
   training and inference scripts can be used out-of-the box: the only additional step needed
   is rejection sampling on the generated samples before training" (E.2). Sampling and training
   are fully decoupled — cheap and stable, but weaker than on-policy RAFT in principle (the
   original RAFT samples from the current model each round; §1).
5. **P-GRAFT (the interesting variant).** For N_S rounds: sample with the *base* model, save
   intermediate latents X_t at step N_I, score only the fully denoised images, accept top-K,
   then train on the *noised intermediate states of accepted trajectories*; next round switches
   back to the base model for sampling ("the model switching ... can be done by simply turning
   off the LoRA adapter"). Theory (Lemma 4.2, Thm 4.4): the true reward-tilted intermediate
   marginals q_t are "exponentially closer to Gaussian" at early (high-noise) steps, so
   intermediate shaping has a bias-variance sweet spot; empirically **N_I = 0.25N is best on
   every T2I eval**, "reverse P-GRAFT" (fine-tuned model in the *later* steps) is significantly
   worse, and results are insensitive to LoRA rank and to (M, K) choice (§6.1, Appendix E.1).
6. **Their T2I result baseline**: SDv2 + LoRA, reward VQAScore, Top-10 of M=100 (GenAI-Bench)
   and Top-1 of M=4 (T2I-CompBench++); both GRAFT and P-GRAFT beat SDv2/SDXL-Base/DDPO, and
   "DDPO did not improve over the baseline even when trained with more samples and FLOPs",
   including DDPO variants with added KL regularization and per-prompt advantage estimators
   (§6.1, E.3). A policy-gradient method failing where RAFT-style selection works is a useful
   prior for a small pixel model with a deterministic reward.
7. **The exact eps-space training step they use for plain GRAFT is just standard diffusion
   training on accepted clean images** (E.2; "training assumes that we start from completely
   denoised samples"). For P-GRAFT they give the eps-target formula when noising an
   intermediate state: `X_t = sqrt(new_abar[t]) X_{t_NI} + sqrt(1-new_abar[t]) eps`, with
   target `eps' = (X_t - sqrt(abar[t]) X_0) / sqrt(1 - abar[t])`, and a betas recalibration
   (`new_betas[0..N_I] = 0`). We only need the plain version (§5).

Practical takeaway: for our plain-PyTorch pixel model, **GRAFT-style off-policy sampling +
eps-MSE on winners is the verified, supported form of "SFT loss on winners"**: sample winner
images with the DDIM sampler, keep top-m per prompt, then run the *identical* training loss as
base training (random t over the full 1000-step schedule, forward-noise the winner image,
predict eps, MSE) with the winner's own prompt as the conditioning — including our 10% context
dropout so CFG keeps working. P-GRAFT (intermediate-step targets) is optional advanced work;
it requires saving intermediate DDIM states and betas recalibration.

### 2.2 What "supervised loss on winners" means for an eps-pred model

Assembled from sources (no single paper spells out our exact config; the composition is
well-supported):
- RAFT's SFT loss is "the loss function of the generative model" (RAFT Alg. 1, §3.2) → for
  DDPM eps-pred that is eps-MSE (our base loss line in
  [31_train.py](<../../scripts/31_train.py>) L254-259).
- GRAFT E.2 confirms training on accepted samples = standard diffusion training scripts on the
  winners (formula quoted above), i.e. sample t ~ Uniform{0..T-1}, `x_t = sqrt(abar_t) x_0 +
  sqrt(1-abar_t) eps`, loss `||model(x_t, t, cond) - eps||^2`, with the prompt's text features
  as `cond` (our CLIP pooled + sequence path, with the same 10% dropout used in pretraining —
  RAFT §5/§4 apply the model's normal training recipe; the paper's SD runs kept LoRA+AdamW).
- Winner images are fed as **clean x_0** (the decoded/palette-snapped final image). Our sampler
  already outputs x_0 as uint8 then palette-snaps ([31_train.py](<../../scripts/31_train.py>) L114-117); snapping before storing is consistent with
  "rejection sampling done on the generated samples" (GRAFT E.2) — we score and store the exact
  pixels we trained the reward on. Caveat: the snapped image is a slightly off-manifold input
  relative to what the DDIM chain produced pre-snap; no fetched source studies snapping
  specifically (**UNVERIFIED**, see §7).

### 2.3 Related families (for context, each verified this session)

- **Policy-gradient alternative**: DDPO treats each denoising step as an action
  (MDP), is ~50x slower than RAFT on the SD task (RAFT Table 9) and in the GRAFT paper failed
  to beat SDv2 at all. If we ever want per-step credit assignment that's the family, not RAFT.
  ([arXiv:2305.13301](https://arxiv.org/abs/2305.13301) via
  [ORCID](https://orcid.org/0009-0006-5288-5826), RAFT §5, GRAFT §6.1.)
- **Differentiable-reward direct backprop (DRaFT / ReFL)**: Clark et al., ICLR 2024,
  [arXiv:2309.17400](https://arxiv.org/abs/2309.17400) — not RAFT (needs a differentiable
  reward and backprop through sampling), but their regularization appendix B.8 is the best
  documented menu of reward-hacking mitigations in diffusion (§4 below).
- **RAFT ≈ REINFORCE without baseline** (LLM evidence, treat as analogy): Liu et al., *The
  Minimalist Approach to LLM Reasoning*, [arXiv:2504.11343v2](https://arxiv.org/html/2504.11343v2):
  keeping **all** positive-reward samples per prompt makes RAFT's gradient equal REINFORCE on
  the reward-weighted distribution (their Eq. 7); keeping only the argmax biases it toward
  high-reward modes; and **prompts where nothing scores above the baseline are dropped entirely
  (never trained on "all-negative" batches)**. Also: "as K increases, using all positives
  becomes less advantageous, and better performance can be achieved by increasing the number of
  RAFT epochs rather than K" (their §4.4) — supports trading sampling compute for more epochs
  per round at high K.
- **Reward-weighted regression family + pretrain-loss anchor**: survey *Alignment of Diffusion
  Models* [arXiv:2409.07253v3](https://arxiv.org/html/2409.07253v3) (Eq. 8 region): reward-weighted
  NLL on model-generated data **plus a pretraining-loss term "to mitigate overfitting to
  D_model"**; Black et al. noted the class becomes online RL when alternating sampling/training
  rounds. Similar: *Bridging the Gap* [arXiv:2412.00122v1](https://arxiv.org/html/2412.00122v1):
  "rapid overfitting" to the reward motivates reward **re-weighting plus a regularizer using
  the pretrain loss** `E[||eps - eps_theta(z|x,t)||^2]` on real/base data.
- **Pixel-space grounding**: Hoogeboom et al., *simple diffusion*,
  [arXiv:2301.11093v2](https://arxiv.org/html/2301.11093v2) — pixel-space epsilon-prediction
  diffusion works end-to-end, and the **cosine schedule must be logSNR-shifted for resolution**
  (SNR of a 2x-downsampled image is 4x higher; "not enough noise is added" at high res) —
  the same family of argument behind our +2.77 shift. Their caution is useful for §5:
  "shifted schedules can only tolerate little guidance [CFG]; interpolated schedules get
  better results with higher guidance weights".

---

## 3. Hyperparameters actually published for diffusion RAFT runs

Every row is from a fetched source at the cited location.

| Setting | RAFT paper, SD-1.5 LoRA (§5, Table 15 [link](https://arxiv.org/html/2304.06767v4)) | GRAFT/P-GRAFT, SDv2 LoRA (§6.1 + Table 13-16 [link](https://arxiv.org/html/2510.02692v1)) | RAFT paper LLM run (Table 14, for analogy) |
|---|---|---|---|
| samples per prompt (K/M) | acceptance 1/K = 0.05 → **K = 20** | **Top-10 of M=100** (GenAI-Bench), **Top-1 of M=4** (T2I-CompBench++) | b = 2048 responses/stage; K=32 named in A.3 curves |
| winners per prompt (m) | 1 (best-of-K) | top-K (10 or 1) | best-of-K ("keep the single highest-reward response") |
| rounds / duration | 100 iters per stage (res. task), 800 (align task); stages not counted in text — **# of stages R: UNVERIFIED** | N_S sampling rounds; T2I total dataset 16k images, then **10 epochs** | update epochs per stage ∈ {1, 4} |
| optimizer / lr | AdamW, **fixed lr 6e-6 (res) / 3e-6 (align)** | **lr 1e-4 constant**, batch 8 | 2e-5 — *the same value as their base SFT lr* |
| batch / sampling batch | b = 10 (res) / 1 (align) per iteration | sampling 50 steps, guidance 7.5, Euler (GenAI) / DDIM eta=1.0 (T2I) | batch 32 |
| parameter handling | **LoRA** on SD-1.5 | **LoRA** (rank-robust; "performance is insensitive to the LoRA rank") | full model |
| KL | none explicit (implicit via top-K selection, per GRAFT theory) | none explicit (same); GRAFT is the KL theory | none (KL only in PPO baseline) |
| sampling vs training model | current model (on-policy RAFT) | **reference model only** (off-policy GRAFT); P-GRAFT switches base↔LoRA per round | current model |
| restart-from-base each round? | no — fine-tune LoRA progressively (implied by "fine-tuning" of the current model; explicit stage restart **UNVERIFIED**) | sampling always from base (LoRA off); training continues on the same adapter — so **the "policy" that samples never drifts, only the adapter grows** | no — iterative from current |
| early stopping | not specified; A.3 says "we should early stop in practice to mitigate the overfitting issue" | not specified; checkpoints per epoch implied | reward curve peak ⇒ stop (A.3) |

What "lr relative to base" means for us: the RAFT paper used for SD a **much smaller absolute lr
than typical base training (3e-6..6e-6) because only LoRA trains**; GRAFT used 1e-4 constant
(LoRA again); the LLM run used RAFT lr = SFT lr. DRaFT (differentiable family, [Table 1](https://arxiv.org/html/2309.17400v2)) used LoRA lrs 4e-4 (small) / 2e-4 (large) with **sqrt decay
`lr*min(10*step^-0.5,1)`**, weight decay 0.1 which "regularizes fine-tuning by pushing
parameters towards the pre-trained weights" (their A.1) — for LoRA, weight decay ≈ soft KL to
base. **None of the fetched RAFT-in-diffusion sources fine-tunes the full model**; our full-UNet
SFT lr must therefore be *chosen*, and the safest sourced translation is: substantially below
our pretraining lr (3e-4 in [31_train.py](<../../scripts/31_train.py>) SIZES), i.e. 1e-5..5e-5 with the same cosine-to-10% schedule we already
have (base recipe) or constant (GRAFT) — both constant (GRAFT Table 14) and cosine-to-10%
(our base) are sourced styles; no source tests full-UNet RAFT lr (**UNVERIFIED** — pick
experimentally in the §6 canary run).

Constant vs cosine for SFT rounds: GRAFT's winning T2I runs used **constant lr 1e-4** (Table 14,
[link](https://arxiv.org/html/2510.02692v1)); the RAFT paper's SD runs used **fixed lr** ("AdamW optimizer with fixed learning rate", §5 Settings). No fetched source runs cosine
annealing inside a RAFT round. Recommendation: constant or a short cosine are both defensible;
sources support "fixed within a round" most directly.

---

## 4. Reward design and reward-hacking failure modes

### Published symptoms (each with source)

1. **Proxy-vs-gold divergence (Goodhart), the general law.** Gao, Schulman, Hilton, *Scaling
   Laws for Reward Model Overoptimization*, [arXiv:2210.10760](https://arxiv.org/abs/2210.10760):
   optimizing a proxy RM too much "can hinder ground truth performance"; the gold score vs
   proxy-KL/BoN-n follows fitted functional forms (RL and best-of-n have *different* forms; BoN
   degrades later), and the KL-penalty coefficient shifts the whole curve. Direct relevance:
   our deterministic scorer is a *hard-coded proxy*; the paper's BoN results say selection-based
   optimization also eventually degrades — it is not immune.
2. **RAFT-specific over-optimization.** RAFT paper §A.3 ([link](https://arxiv.org/html/2304.06767v4)): with a
   weaker proxy RM, "the gold reward drops typically when the proxy reward oscillates at a fixed
   level or increases in a much slower rate ... **we should early stop in practice**"; RAFT is
   *more robust to reward noise/scale than PPO because it only uses ranking information*
   (their calibration + noisy-reward experiments) — favorable for a deterministic pixel reward
   whose absolute scale is arbitrary.
3. **Visual collapse (the classic diffusion symptom).** DPOK §5.3,
   [arXiv:2305.16381v2](https://arxiv.org/html/2305.16381v2): RL fine-tuning **without KL
   regularization "can generate lower-quality images (e.g., over-saturated colors and unnatural
   shapes)"**; KL regularization (per-step trajectory KL to the pretrained model, their §4.1)
   keeps reward high *and* aesthetic score sane; supervised fine-tuning with KL "mitigates some
   failure modes ... but suffers from lower reward".
4. **Collapse to a single image even with selection methods.** DRaFT §B.8,
   [arXiv:2309.17400v2](https://arxiv.org/html/2309.17400v2): "A common result of reward hacking
   is a collapse to a single, high-reward image"; reward-model dropout (even 0.95) did **not**
   prevent collapse; an intra-batch LPIPS dissimilarity term raised diversity "at the expense of
   the aesthetic score" and made "overly stylized images". GRAFT §6.2 filters duplicate winners
   for binary rewards to avoid mode collapse.
5. **High reward + broken quality at diffusion scale, current literature.** GARDO,
   [arXiv:2512.24138v1](https://arxiv.org/html/2512.24138v1): proxy scores increase "while real
   image quality deteriorates and generation diversity collapses"; reference-KL regularization
   prevents hacking but "compromise[s] sample efficiency and impede[s] exploration" — they
   gate the regularizer adaptively. Their symptom taxonomy (noise/artifacts at high proxy
   score) is what our eval grid must catch.
6. **Multi-component reward weighting is delicate.** Multi-reward example
   ([Springer 2026 NFT paper](https://link.springer.com/content/pdf/10.1007/s11042-026-21724-6.pdf)):
   pushing the weight of one component (rarity) to 0.95 while starving the aesthetic component
   raised its own metric but "performance rapidly deteriorates" (Clean-FID 23→61). Our scorer
   mixes palette/silhouette/outline/fill/symmetry/CLIP terms — the same failure direction
   applies (see §4 mitigations). Distant analogue but consistent: OTQL
   ([alphaxiv 2607.06262](https://www.alphaxiv.org/abs/2607.06262)) uses **weight clamping**
   plus rejection sampling (N=5 candidates "suffice to obtain meaningful gains") in offline
   flow-model RL.
7. **Pixel/small-model specific reports: none found.** Searches for pixel-art reward-hacking
   issue threads found nothing citable (GitHub MCP server was down this session). Marked
   **UNVERIFIED**; we rely on the analogues above. Our predicted pixel-domain hackings
   (design hypotheses, not sourced claims — verify in §6 run):
   - palette-membership term alone → collapse to one or two palette colors (maximizes trivially);
   - background-validity + fill-ratio terms → small solid blobs (few pixels, clean background);
   - symmetry term → mirrored blur blobs;
   - CLIP-text term at 16px → CLIP ViT-B/32 is fed a 224-upsample of a 16px nearest-neighbor
     image (out-of-distribution input; treat its cosine as a weak tie-breaker, weight ≤
     silhouette/palette terms) — **UNVERIFIED** whether CLIP rewards correlate with human
     judgment at 16px nearest-upsampling.

### Mitigations with published support (mapped to our run design)

| Mitigation | Source | How it lands in `33_raft.py` |
|---|---|---|
| Round-count limit + early stop at reward plateau | RAFT A.3 ("early stop when proxy oscillates/plateaus while gold drops"); Gao 2210.10760 | log per-round reward mean + holdout-reward; stop on plateau/decline; hard cap R ≤ 4-6 |
| KL leash on eps-pred model: `beta * MSE(eps_theta, eps_ref)` vs frozen reference/EMA base | DPOK §4.1/§5.3 (trajectory KL = eps-difference penalty, improves quality at modest reward cost); DRaFT B.8 (same term) | optional `--kl-beta`; reference = frozen epoch ckpt loaded second, no-grad |
| Weight decay toward base (LoRA-style soft anchor) | DRaFT A.1 (wd 0.1 = pull to pretrained for LoRA); DPOK KL | for full-UNet: keep wd 0.01 (already ours) + consider low-rank adapter instead of full FT |
| LoRA-scaling / model soup fallback | DRaFT B.8: "LoRA scaling ... more effective than [early stopping and KL]" | for full FT: checkpoint averaging of round-r ckpt with base (`w*r + (1-r)*base`) as an inspection knob |
| Cap/clip reward components; re-weight so no component dominates | GARDO; Springer weight-imbalance; Bridging-the-Gap (re-weight + pretrain-loss regularization) | scorer returns dict + capped sum; log component means per round |
| Keep a real-data pretrain-loss term mixed into SFT batches | Survey 2409.07253 Eq.8 region; Bridging-the-Gap §3.3 | `--real-mix 0.5`: half winner data, half original corpus draws |
| Filter duplicate winners (mode-collapse guard) | GRAFT §6.2 | dedupe winners by exact pixel hash per prompt before assembly |
| Track diversity explicitly | DRaFT B.8, GARDO, Gao (BoN curve) | unique-image rate + mean pairwise pixel-Hamming on fixed eval grid each round |
| Visual eval every round, not just reward | DPOK Fig 4, GARDO | fixed `eval_prompts.txt` grid PNG per round, same seeds (our `sample_grid` pattern) |

---

## 5. `scripts/33_raft.py` — plain-PyTorch pseudocode

Conventions from our repo ([31_train.py](<../../scripts/31_train.py>),
[15_sample_crossattn.py](<../../scripts/15_sample_crossattn.py>)):
`load_module` 14/13, `abar = sigmoid(logit(cumprod cosine betas)+shift)` with `logsnr_shift`
from the checkpoint, bf16 autocast, `t14.ddim_sample_ctx(model, abar, y, ctx, mask, cfg, device,
n_steps)`, `t14.drop_context`, `t14.t04.EMA`, palette snap via `cdist` against
`data/palette_full.pt`, ckpt dict `{model, model_cfg, logsnr_shift, epoch, step, opt, ema}`,
`log_event(ev=...)` appends `run_log.jsonl`. Corpus format: `X uint8 [N,3,16,16]` tensor +
captions list (jsonl rows `{"caption": ...}`) — winners serialize exactly like
`sprites_all_uint8.pt` + `captions_*.jsonl` so any later run can append them.

Sources supporting the shape of this loop: RAFT Alg. 1 (§1); GRAFT Alg. 7 + E.2 (sampling from
a frozen model, standard eps-MSE training on winners, constant lr, several epochs per sampled
dataset); GRAFT §6.2 (duplicate filtering); RAFT A.3 + Gao (early stop / round cap);
minimalist 2504.11343 (optionally keep all positives; never train on prompts where nothing
beats baseline); DPOK/DRaFT (optional eps-KL term). Per-line source tags in comments.

```python
# scripts/33_raft.py - RAFT/GRAFT round loop for the pixel DDPM.
# python scripts/33_raft.py --ckpt runs/medium/ckpt_ep15.pt --rounds 4 --k 64 --m 8 ...
def main():
    # ---- same prologue as 31_train.py (args, load_module t14/m13, device, seed,
    #      CLIP encoder+tokenizer, palette pal = data/palette_full.pt) ----
    ck = torch.load(args.ckpt, map_location=device)
    model = m13.UNetCrossAttn(**ck["model_cfg"]).to(device); model.load_state_dict(ck["model"])
    shift = float(ck["logsnr_shift"])                       # follow the schedule the model was
    abar = t14.t04.cumprod_betas_shifted(args.timesteps, shift)  # trained on (15_sample pattern)
    ema = t14.t04.EMA(model, 0.999)                         # keep EMA warm (31_train convention)
    ref = clone_of(model).requires_grad_(False) if args.kl_beta > 0 else None  # eps-KL leash (DPOK 4.1)
    run_log = ROOT / f"runs/raft_{args.name}/run_log.jsonl"; log_event = ...  # 31_train pattern
    log_event(ev="raft_start", base=args.ckpt, rounds=args.rounds, k=args.k, m=args.m,
              cfg_scale=args.cfg, sft_lr=args.lr, ddim_steps=args.ddim_steps,
              commit=git_commit(), seed=args.seed)

    prompts = [r for r in load_prompt_pool()]               # raw captions from the corpus pool
    eval_prompts = first_8(data/eval_prompts.txt)           # fixed eval grid, never trained on

    for rnd in range(1, args.rounds + 1):
        # ---------- 1. sample (off-policy option: keep `model` frozen at round start copy;
        #              on-policy option per RAFT Alg.1: current weights. Sources: RAFT
        #              Alg.1 (current), GRAFT Alg.7 (reference) - default: current) ----------
        samp_model = ema_eval_model(model, ema)             # sample with EMA weights (ours: EMA is the
        samp_model.eval())                                  #  deployable model; 31_train uses EMA grid)
        winners_u8, winner_caps, all_rewards = [], [], []
        for prompt_batch in chunks(prompts, args.prompt_batch):
            for p in prompt_batch:
                y, ctx, mask = encode_texts(encoder, tokenizer, [p], device)      # raw prompt
                with torch.no_grad():
                    x = t14.ddim_sample_ctx(samp_model, abar,
                        y.expand(args.k,-1), ctx.expand(args.k,-1,-1), mask.expand(args.k,-1),
                        cfg=args.cfg, device=device, n_steps=args.ddim_steps)     # our DDIM + CFG
                    u8 = ((x + 1) * 127.5).clamp(0, 255).byte()                   # palette snap,
                    u8 = snap_to_palette(u8, pal)                                 # 31_train L114-117
                rw = [scorer(u8[i], p) for i in range(args.k)]                    # dict+float, see below
                order = sorted(range(args.k), key=lambda i: -rw[i]["total"])
                keep = []
                for i in order[:args.m]:                                          # top-m
                    if args.min_gain and rw[i]["total"] <= base_reward_of(p): continue  # drop non-positive
                    img = u8[i]                                                   # "never train on
                    if sha1(img) not in seen_hashes(p):                           #  duplicates", GRAFT 6.2
                        keep.append(img); seen_hashes(p).add(sha1(img))
                winners_u8 += keep; winner_caps += [p] * len(keep)
                all_rewards += [r["total"] for r in rw]
        save_winners(f"winners_r{rnd:02d}_uint8.pt", torch.stack(winners_u8))     # corpus format
        log_event(ev="sample", round=rnd, n_winners=len(winners_u8),
                  reward_mean=mean(all_rewards), reward_p90=pct(all_rewards,90), ...)

        # ---------- 2. short SFT on winners (loss identical to base training: eps-MSE,
        #              random t over all 1000, text cond for THAT prompt + CFG dropout) ----
        W = torch.stack(winners_u8).to(device)
        n = W.shape[0]; steps_per_epoch = ceil(n / args.sft_batch)
        total = args.sft_epochs * steps_per_epoch
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)   # lr below base;
        sched = constant_lr(args.lr)  # GRAFT Table 14 (constant). Alternative: our base cosine.      GRAFT/RAFT
        for s in range(total):
            j = torch.randint(n, (args.sft_batch,), device=device)                   # winner rows
            x_w = W[j].float() / 127.5 - 1.0
            if args.real_mix > 0 and random() < args.real_mix:     # pretrain-loss anchor,
                j2 = torch.randint(n_corpus, (args.sft_batch,), device=device)       # survey 2409.07253
                x_w = real_batch(j2)                                                 # / Bridging-Gap 3.3
                batch_caps = corpus_caps(j2)
            else:
                batch_caps = [winner_caps[int(a)] for a in j]
            y, ctx, mask = encode_texts(encoder, tokenizer, batch_caps, device)
            y, ctx, mask = t14.drop_context(y, ctx, mask, B, device)                 # 10% CFG dropout
            t = torch.randint(args.timesteps, (B,), device=device)                   # full 0..999,
            eps = torch.randn_like(x_w); a = abar[t][:,None,None,None]               # shifted cosine abar
            xn = a.sqrt()*x_w + (1-a).sqrt()*eps
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(xn, t, y, ctx, mask)
                loss = F.mse_loss(pred, eps)
                if ref is not None:
                    loss = loss + args.kl_beta * F.mse_loss(pred, ref(xn, t, y, ctx, mask))  # DPOK/DRaFT
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # cheap guard; no source, ours
            opt.step(); ema.update(model)
            if s % 50 == 0: log_event(ev="sft_step", round=rnd, step=s, loss=..., lr=...)

        # ---------- 3. round evaluation + early-stop gate ----------
        eval_model = ema_eval_model(model, ema); eval_model.eval()
        grid = sample_grid(eval_model, abar, encoder, tokenizer, pal, device,
                           eval_prompts, cfg=2.5, n_steps=32,
                           save=f"runs/raft_{name}/grid_r{rnd:02d}.png")              # same seeds
        ev = eval_holdout(eval_model)      # reward on held-out prompts + unique-rate + Hamming
        ckpt = {"model": eval_model.state_dict(), "model_cfg": model.cfg,
                "logsnr_shift": shift, "epoch": ck["epoch"], "step": step,
                "opt": opt.state_dict(), "ema": [s.cpu() for s in ema.shadow],
                "raft_round": rnd, "raft_base": args.ckpt}                            # ckpt + per-round
        torch.save(ckpt, f"runs/raft_{name}/ckpt_raft_r{rnd:02d}.pt")                 # resume works
        log_event(ev="round_end", round=rnd, **ev, ckpt=...)
        if ev["reward_mean"] - prev < args.min_gain and rnd >= args.min_rounds:
            log_event(ev="early_stop", round=rnd); break                              # RAFT A.3
        prev = ev["reward_mean"]
```

Scorer contract (our deterministic reward; each component capped before summing — GARDO /
Springer weight-imbalance evidence): `scorer(u8_img, prompt) -> {"total": float,
"palette": a, "silhouette": b, "outline": c, "fill": d, "symmetry": e, "clip": f}`, weights in
the script, all component means logged per round so a component taking over is visible
(imbalance failure documented in the Springer multi-reward ablation).

Choices and what the sources support:
- **Sample with EMA weights**: our convention (31_train evaluates/deploys EMA); no external
  source either way — **UNVERIFIED**, flag.
- **CFG at sampling time inside RAFT**: DRaFT used guidance 7.5 "both at train-time and
  test-time" (their A.1) and the RAFT-SD runs used stock SD sampling; simple diffusion warns
  shifted schedules "tolerate little guidance". Our CFG 2.0–2.5 with shift +2.77 is our normal
  regime, so keeping `--cfg` at deployment value is the self-consistent choice (winner = what we
  would actually ship). No source tests CFG-baked-in winners for RAFT — **UNVERIFIED**.
- **eps-KL term** `kl_beta`: start at 0 (pure RAFT, GRAFT says selection ≈ implicit KL); turn
  on (e.g. 0.01–0.1) only if the round grid shows DPOK-style oversaturation. Note DPOK
  computes it at trajectory steps; we approximate at one random t (closer to DRaFT-B.8's
  "last denoising step" variant — they computed at last step, we can too; both untested here).
- **restart vs continue**: default = continue from previous round (on-policy RAFT, RAFT Alg. 1);
  if reward rises while the grid degrades, re-run with an off-policy variant: sample all rounds
  from the frozen base and train once (GRAFT Alg. 7 — "standard training scripts out of the
  box", decoupled sampling).

---

## 6. Validation plan before touching the real model (tiny synthetic)

Goal: prove the *loop mechanics* (sampler → scorer → winner assembly → SFT → ckpt → log) and
observe both improvement and a hack, at toy cost. All knobs below are ours to tune (no
published tiny-run exists to copy; the per-round *structure* sizes come from §3 sources).

1. Build `tests/raft_canary/`: a copy of the trainer core (or run `33_raft.py --tiny`) on
   **3 captions** ("a red key", "a blue shield", "a green potion") from our compositional set,
   starting from the existing `small` epoch checkpoint (fast sampling).
2. Reward with a deliberate twist (hack bait):
   `total = 0.5*palette_ok + 0.3*color_matches_caption + 0.2*(1 - mean_luminance)` — the
   luminance term rewards dark/empty images, so an unregularized run *should* drift toward
   tiny dark sprites. If the loop works we see reward up **and** the hack appear; that proves
   the eval grid (not the number) is the real judge (DPOK Fig. 4 lesson).
3. Round config: K = 32, m = 4, sft_epochs = 2, lr = 3e-5 constant, R = 3, dedupe on,
   real_mix 0 (pure) for rounds 1–2, real_mix 0.5 + kl_beta 0.05 for round 3 as the rescue.
4. Metrics per round on a **fixed eval grid** (3 train prompts + 3 held-out prompts, 8 seeds
   each, seed 7 fixed): mean reward (train + holdout), unique-image rate, mean pairwise pixel
   Hamming, and the PNG grid itself.
5. Pass criteria to graduate to the real model: (a) train+holdout reward rises across rounds;
   (b) grid quality visibly holds on round ≤ 2; (c) round 3 (with anchor terms) recovers the
   hacked metric without erasing the reward gain; (d) holdout-reward ≤ train-reward (no pure
   memorization); (e) a control run SFT'd on **random (unranked) K samples** shows *less*
   reward gain — this control is the RAFT paper's own style of baseline comparison (§4.1 SFT vs
   RAFT-K comparisons).
6. Also log per-component reward to confirm the luminance term is what diverged.

---

## 7. Open questions / thin sources

- **No published pixel-space / tiny-model RAFT run.** Everything here is SD-scale LoRA (2304.06767
  §5, 2510.02692 §6.1). Our regime (16x16, full-UNet, deterministic reward) is extrapolation; the
  canary run in §6 is the substitute. UNVERIFIED: right K/m/lr for a 14–27M-param pixel UNet.
- **Number of RAFT rounds for diffusion**: RAFT paper doesn't report its SD stage count; GRAFT
  does N_S sampling rounds then one training pass (10 epochs) instead of R separate SFT loops —
  the two published variants differ on the *iterate-vs-batch-once* axis (§3 table). Both work
  per their own numbers; neither tested >10 rounds.
- **CFG × RAFT interaction** (training on CFG-guided winners) — no fetched source addresses it;
  simple diffusion's "shifted schedules tolerate little guidance" note (2301.11093 §3.1) hints
  it matters at our shift. Run A/B in the canary (`--cfg 1.0` vs `2.5`).
- **Palette-snap before x_0 into the loss**: winners stored post-snap (scored object = trained
  object); no source validates snapping-vs-not for eps-MSE targets. UNVERIFIED, A/B it.
- **CLIP at 16px nearest-upsampled**: no source on ViT-B/32 cosine reliability at 16px; keep its
  weight small until the canary measures its correlation with the visual grid.
- **Full-UNet weight decay as KL-anchor**: DRaFT's "wd pulls LoRA to base" argument does not
  transfer to full-FT (wd pulls to zero) — our anchor is the real_mix term instead; no source
  quantifies the right mix ratio (survey/Bridging-Gap use pretrain loss but don't give ours a
  number).
- **TRL RAFT trainer** removed from docs (`.../main/en/raft_trainer` 404) — not usable as a
  reference; LMFlow's RAFT is LLM-only. No fetched source has a *diffusion* RAFT reference repo
  with issues/discussions to mine (GitHub MCP server down this session; marked UNVERIFIED,
  worth revisiting for troubleshooting threads on RSO/RSO-diffusion repos).
- **RSO paper identity** (reward-weighted-regression diffusion variant cited by GRAFT §1 and the
  hyper.ai summary): exact arXiv id UNVERIFIED (arXiv API searches did not resolve it).
- **P-GRAFT for pixel DDPMs**: intermediate-state targets (noised winner latents + betas
  recalibration, GRAFT E.2) verified on SDv2 latents; applying it to our 1000-step shifted
  pixel schedule is untested (paper itself frames generality as future work).

---

## Sources (fetched 2026-12-02/03)

1. RAFT: Reward rAnked FineTuning (Dong et al., TMLR 2023) — https://arxiv.org/abs/2304.06767 , full text https://arxiv.org/html/2304.06767v4 (Alg. 1 §3.2; §5 + Tables 9/15; Tables 14; §A.3; Appx C LMFlow).
2. GRAFT / P-GRAFT: Fine-Tuning Diffusion Models via Intermediate Distribution Shaping (ICLR 2026) — https://arxiv.org/abs/2510.02692 , https://arxiv.org/html/2510.02692v1 (§3 Lemma 3.2/Thm 3.5; §4 + Thm 4.4; Alg. 7 Appx C; §6.1 + Tables 2/4; Appx E.1/E.2 Tables 13–16 + P-GRAFT eps formulas; §6.2 dedupe). ICLR list: https://www.paperdigest.org/pt/paper/2026/06/fine-tuning-diffusion-models-via-intermediate-distribution-shaping-iclr-2026.html ; summary: https://beta.hyper.ai/cn/papers/iclr__2026__DYjyFDn8K7 .
3. Predecessor: Rejection Sampling Based Fine Tuning Secretly Performs PPO — https://openreview.net/pdf?id=yQ2UivKlir .
4. DRaFT: Directly Fine-Tuning Diffusion Models on Differentiable Rewards (ICLR 2024) — https://arxiv.org/abs/2309.17400 , https://arxiv.org/html/2309.17400v2 (A.1 Table 1 + optimization/sampling paragraphs; B.8 over-optimization/mitigations/diversity).
5. DPOK (Fan et al.) — https://arxiv.org/abs/2305.16381 , https://arxiv.org/html/2305.16381v2 (§4.1 KL formulation, §5.3 ablation).
6. DDPO (Black et al.) — https://arxiv.org/abs/2305.13301 (id confirmed via https://orcid.org/0009-0006-5288-5826 ; behavior claims via RAFT §5, GRAFT §6.1).
7. Gao, Schulman, Hilton: Scaling Laws for Reward Model Overoptimization — https://arxiv.org/abs/2210.10760 .
8. The Minimalist Approach to LLM Reasoning: from Rejection Sampling to REINFORCE — https://arxiv.org/html/2504.11343v2 (Eq. 4/6/7, §4.2, §4.4). LLM-domain analogy.
9. simple diffusion (Hoogeboom et al.) — https://arxiv.org/abs/2301.11093 , https://arxiv.org/html/2301.11093v2 §3.1 (logSNR shift; guidance caution).
10. Survey: Alignment of Diffusion Models: Fundamentals, Challenges, and Future — https://arxiv.org/html/2409.07253v3 (reward-weighted NLL + pretrain-loss term, Eq. 8 region).
11. Bridging the Gap: Aligning T2I Diffusion with Specific Feedback — https://arxiv.org/html/2412.00122v1 (re-weighting + pretrain-loss regularization vs rapid overfitting).
12. GARDO: Reinforcing Diffusion Models without Reward Hacking — https://arxiv.org/html/2512.24138v1 (hacking symptoms; KL-leash cost; adaptive gating).
13. Multi-reward weighting ablation example (NFT diffusion, Springer 2026) — https://link.springer.com/content/pdf/10.1007/s11042-026-21724-6.pdf (reward-weight imbalance → quality collapse).
14. OTQL (flow RL; weight clamping + rejection sampling N=5) — https://www.alphaxiv.org/abs/2607.06262 . Distant analogue.
15. LMFlow (official RAFT toolkit) — https://github.com/OptimalScale/LMFlow (verified via GitHub API).
16. TRL RAFT docs removed: https://huggingface.co/docs/trl/main/en/raft_trainer (404 this session); raw trainer files 404 at v0.11.0/v0.12.1/main.
17. Community alignment KB (RAFT/RFT/BoN survey notes) — https://huggingface.co/datasets/abksunited/knowledge-base/blob/main/topics/algorithms/rejection-sampling-and-bon.md ; https://github.com/xian-xiu/awesome-alignment .
18. Project conventions (local): scripts/31_train.py (base recipe, EMA, logsnr shift, run_log.jsonl, sample_grid, palette snap, ckpt keys), scripts/15_sample_crossattn.py (resume-by-model_cfg, ddim_sample_ctx, cfg default), scripts/24_palette.py, scripts/25_bestofn.py.
