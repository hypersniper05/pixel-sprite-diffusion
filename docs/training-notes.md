# Pixel-Art Diffusion Model

Text-to-pixel-art: a 16x16 DDPM U-Net with CLIP cross-attention, trained on
~1.77M captioned sprites. Trained on the RTX 5090; tested in the browser.

## Everyday commands

    # train (or resume) one of the three sizes
    .\.venv\Scripts\python.exe scripts\31_train.py --size small
    .\.venv\Scripts\python.exe scripts\31_train.py --size large --resume runs\large\ckpt_ep06.pt

    # test models in the browser  ->  http://localhost:7860
    .\.venv\Scripts\python.exe scripts\26_webui.py

    # watch loss curves + per-epoch sample grids  ->  http://localhost:6006
    .\.venv\Scripts\python.exe -m tensorboard.main --logdir runs

## Folder map

    data/     the corpus (images + captions + palette) - don't delete
    scripts/  live pipeline: data -> model -> train -> sample -> webui
    tests/    archived one-off experiments and superseded trainers
    runs/     training output: checkpoints + tensorboard logs per run
    .hf_cache CLIP weights cache (offline)

## Key facts

- Corpus: Pixel Art Atlas (1.41M) + azygod/pixelart-172k (172k) +
  compositional pairs (20k) = 1,597,636 images. ALL of it trains - no
  held-out set. The judges are TensorBoard sample grids and the webui,
  not val loss.
- Data recipe v2 (new runs from 2026-12-03; see DATA_V2 in 31_train.py):
  crisp sources only = the 1.4M atlas sprites. Dropped from training (files
  stay in data/): azygod (32px art downscaled to 16 - soft, no outline - and
  its short captions made short prompts pull that look) and the 20k two-object
  composites (8px blurred halves). `--azygod tag|keep` / `--comp keep` bring
  them back. 15% of atlas samples are captioned by subject alone ("castle");
  8,192 sprites are held out for a per-epoch loss. Runs up to medium_v2 used
  the old recipe (everything trains, captions as-is); resumes keep theirs.
- Sizes (scripts/31_train.py SIZES table): small 14.4M params (base_ch 64,
  2 resblocks/level), medium (96, 3), large (128, 4). The model cfg is
  stored inside every checkpoint; the webui builds the right size itself.
- Prompts are RAW captions ("red dragon egg") - no "a pixel art of" wrapper.
- Schedule: cosine betas + logSNR shift +2.77 (saved in ckpt, samplers follow).
