# Pixel Sprite Diffusion

Pixel Sprite Diffusion makes 16x16 pixel-art sprites from a text prompt.
The project has three models: small, large, and xl.
Each model is an ONNX file. It runs in a browser, in Python, or in an ONNX Runtime app.
The ONNX runtime code does not need PyTorch.

![Sprites made by the xl model](release/samples.png)

Each row shows ten sprites from one prompt, made by the xl model with 32 steps.
The prompts are: red dragon, blue potion, knight with sword, castle, treasure chest, green slime.

- **Try it in a browser:** https://hypersniper05.github.io/pixel-sprite-diffusion/
- **Try it on Hugging Face:** https://huggingface.co/spaces/Hypersniper/pixel-sprite-diffusion
- **Model files:** https://huggingface.co/Hypersniper/pixel-sprite-diffusion

## Models

| Model | Parameters | ONNX file | Total download | Held-out loss |
|---|---|---|---|---|
| small | 13.4M | 25.8 MB | 88 MB | 0.0709 |
| large | 90.5M | 173 MB | 235 MB | 0.0674 |
| xl | 201.5M | 385 MB | 447 MB | 0.0663 |

The total download includes the text encoder (61 MB) and the tokenizer data (0.5 MB).
All three models share the text encoder and the tokenizer data.
The held-out loss is the noise-prediction error on 8,192 sprites that the training did not use.
A lower value is better.

## Run it in a browser

1. Open https://hypersniper05.github.io/pixel-sprite-diffusion/.
2. Select a model.
3. Type a prompt, for example `blue potion`.
4. Click **Generate**.

The page downloads the model one time and keeps it in the browser cache.
The model runs on your computer. The page does not send your prompt to a server.
The page uses the graphics card if the browser supports WebGPU. If not, it uses the processor.

## Run it in Python

You need Python 3.10 or later.

1. Install the packages.

   ```
   pip install onnxruntime numpy pillow huggingface_hub
   ```

2. Download the runtime and the small model (88 MB).

   ```
   hf download Hypersniper/pixel-sprite-diffusion pixelart_onnx.py onnx/config.json onnx/clip_text.onnx onnx/clip_merges.txt onnx/unet_small.onnx --local-dir pixel-sprite-diffusion
   ```

3. Make sprites.

   ```
   cd pixel-sprite-diffusion
   python pixelart_onnx.py "red dragon" --model small --n 8 --out dragon.png
   ```

The command writes one PNG file with eight sprites.
For more detail, add `onnx/unet_large.onnx` or `onnx/unet_xl.onnx` to step 2.
Then use `--model large` or `--model xl` in step 3.
Use `--seed 1` to get the same sprites each time.
Use `--steps` and `--cfg` to change the number of steps and the guidance strength.

You can also call the code from Python. Run it in the `pixel-sprite-diffusion` folder:

```python
from pixelart_onnx import PixelArt, sheet

pa = PixelArt("onnx", model="small")
sprites = pa.sample("blue potion", n=8, steps=32, cfg=1.5, seed=1)   # uint8 array [8, 16, 16, 3]
sheet(sprites, scale=16).save("potion.png")
```

## Run it in JavaScript

`web/pixelart.js` contains the tokenizer and the sampler. It has no dependencies.
Give it ONNX Runtime Web and the model files.

```js
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
import { ClipTokenizer, PixelArt } from "./pixelart.js";

const base = "https://huggingface.co/Hypersniper/pixel-sprite-diffusion/resolve/main/onnx/";
const cfg = await (await fetch(base + "config.json")).json();
const tokenizer = new ClipTokenizer(await (await fetch(base + cfg.merges)).text());
const clip = await ort.InferenceSession.create(base + cfg.clip, { executionProviders: ["wasm"] });
const unet = await ort.InferenceSession.create(base + cfg.models.small.file, { executionProviders: ["webgpu", "wasm"] });

const engine = new PixelArt(ort, cfg, tokenizer, clip, unet);
const rgb = await engine.sample("red dragon", { n: 4, steps: 32, cfg: 1.5, seed: 1 });   // Uint8Array, 4 x 16 x 16 x 3
```

## Prompts

Short prompts give the best results. Name a subject. You can add a color or one detail.

- `castle`
- `blue potion`
- `knight with sword`
- `small house with red roof`

The models read English only. The models read a maximum of 18 tokens, which is about 12 words. The models ignore the rest of a longer prompt.

## Speed

These times are for 32 steps on one desktop computer. Your times can be different.

| Where | small | large | xl |
|---|---|---|---|
| Python, processor, 8 sprites, with load time | 4.6 s | 5.5 s | 8.7 s |
| Browser, graphics card (WebGPU), 2 sprites | 1.2 s | 1.4 s | 1.6 s |
| Browser, processor (one thread), 2 sprites | 4 s | 15 s | 32 s |

## How it works

1. The tokenizer splits the prompt into CLIP tokens.
2. The CLIP ViT-B/32 text encoder reads the tokens.
3. The sampler starts with random noise.
4. A U-Net removes the noise in steps. Cross-attention to the prompt tokens guides each step.
5. The sampler moves each pixel to the nearest color of the training palette.

The sampler is DDIM with classifier-free guidance. The default is 32 steps with guidance 1.5.
The noise schedule is a cosine schedule with 1000 steps and a log-SNR shift of 2.77.

## Files

| Path | Contents |
|---|---|
| `web/` | The browser page: `index.html`, `pixelart.js`, `site.js` |
| `release/pixelart_onnx.py` | The Python runtime: tokenizer, sampler, command line |
| `release/onnx/` | The ONNX files and `config.json`. Git does not track the `.onnx` files. Get them from Hugging Face. |
| `scripts/31_train.py` | The training script |
| `scripts/13_model_crossattn.py` | The U-Net |
| `scripts/40_export_onnx.py` | The ONNX export |
| `scripts/41_verify_onnx.py` | The check of the ONNX files against PyTorch |
| `scripts/42_test_web.py` | The check of the browser code against the Python runtime |
| `docs/training-notes.md` | Working notes from the training runs |

## Training

The training data is the [Pixel Art Atlas](https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m).
The data has 1.4 million captioned 16x16 sprites with a CC0 license.
The training used 1,397,114 sprites. It kept 8,192 sprites apart to measure the held-out loss.

| Setting | small | large | xl |
|---|---|---|---|
| Base width | 96 | 128 | 192 |
| Width multipliers | 1, 2, 2 | 1, 2, 4 | 1, 2, 4 |
| Residual blocks for each level | 2 | 4 | 4 |
| Epochs | 25 | 25 | 20 |
| Learning rate | 4e-4 | 2e-4 | 1.5e-4 |

All three models use batch size 128, AdamW, an EMA of 0.999, and 10% prompt dropout.
For 15% of the samples, the caption is the subject only, for example `castle`.
All three models have self-attention at 16x16, 8x8, and 4x4.

To train a model, you need PyTorch with CUDA and the prepared data in `data/`.

```
python scripts/31_train.py --size small --epochs 25 --name my_small
```

To export and check the models:

```
python scripts/40_export_onnx.py
python scripts/41_verify_onnx.py
python scripts/42_test_web.py
```

To open the browser page with local model files:

```
python -m http.server 8765
```

Then open http://localhost:8765/web/?models=../release/onnx/.
Without `?models=`, the page gets the model files from Hugging Face.

## Size of the ONNX files

The export keeps the files small with two methods.

- **U-Net:** the file stores the weights as 16-bit floats. ONNX Runtime changes them to 32-bit floats when it loads the file.
- **Text encoder:** the file stores each large weight matrix as 8-bit numbers with one scale for each output. This decreases the size from about 240 MB to 61 MB.

The calculations use 32-bit floats in both cases. The files run on each ONNX Runtime backend.
The smaller storage changes the results a small amount.
With the same start noise, 76% to 78% of the pixels are identical to full-precision PyTorch.
The mean color difference is about 1 of 255.
An 8-bit U-Net changed about half of the pixels in a test, so the U-Net stays at 16 bits.

## Limits

- The sprites are 16x16 pixels. The models cannot make other sizes.
- The captions of the training data are approximate. A color in the prompt does not always match the sprite.
- A computer program made the training sprites. The models copy that style.
- The models do not write text and do not draw exact numbers of objects.
- The background is a flat color. It is not transparent.

## Credits

- Training data: [Pixel Art Atlas](https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m) by Angais, CC0.
- Text encoder: [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) by OpenAI, MIT license.
- Runtime: [ONNX Runtime](https://onnxruntime.ai), MIT license.

## License

The code and the model weights have the MIT license.
