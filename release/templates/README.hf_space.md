---
title: Pixel Sprite Diffusion
emoji: 🎮
colorFrom: indigo
colorTo: purple
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: 16x16 pixel-art sprites from text, in your browser
models:
  - {{HF_MODEL}}
---

# Pixel Sprite Diffusion

Type a prompt and get 16x16 pixel-art sprites.
The model runs in your browser with ONNX Runtime Web. The page does not send your prompt to a server.

1. Select a model: small, large, or xl.
2. Type a prompt, for example `blue potion`.
3. Click **Generate**.

The page downloads the model one time and keeps it in the browser cache.
The page uses the graphics card if the browser supports WebGPU. If not, it uses the processor.

- Model files: https://huggingface.co/{{HF_MODEL}}
- Code and training scripts: https://github.com/{{GITHUB_REPO}}
