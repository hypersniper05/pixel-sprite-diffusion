// Text-to-pixel-art in the browser: CLIP tokenizer, DDIM sampler, palette snap.
// No dependencies of its own - pass in onnxruntime-web as `ort`.
// The Python twin of this file is pixelart_onnx.py; both are checked against PyTorch.

const SOT = 49406, EOT = 49407;
const CONTRACTIONS = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];
// CLIP's word splitter: contractions, letter runs, single digits, runs of anything else
const WORD_RE = /'s|'t|'re|'ve|'m|'ll|'d|\p{L}+|\p{N}|[^\s\p{L}\p{N}]+/gu;

function byteChars() {
  const bs = [];
  for (let b = 33; b < 127; b++) bs.push(b);
  for (let b = 161; b < 173; b++) bs.push(b);
  for (let b = 174; b < 256; b++) bs.push(b);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n++); }
  const map = new Array(256);
  bs.forEach((b, i) => { map[b] = String.fromCodePoint(cs[i]); });
  return map;
}

export class ClipTokenizer {
  // mergesText: the lines of clip_merges.txt. The vocabulary follows from the merge
  // list: 256 bytes, 256 word-final bytes, one entry per merge, then the two markers.
  constructor(mergesText) {
    const merges = mergesText.split("\n").filter(Boolean).map(l => l.split(" "));
    this.byte = byteChars();
    // the byte table is indexed by byte value; the vocabulary uses CLIP's own byte order
    const order = [];
    for (let b = 33; b < 127; b++) order.push(b);
    for (let b = 161; b < 173; b++) order.push(b);
    for (let b = 174; b < 256; b++) order.push(b);
    for (let b = 0; b < 256; b++) if (!order.includes(b)) order.push(b);
    this.ids = new Map();
    order.forEach((b, i) => { this.ids.set(this.byte[b], i); this.ids.set(this.byte[b] + "</w>", 256 + i); });
    merges.forEach((m, i) => this.ids.set(m[0] + m[1], 512 + i));
    this.rank = new Map(merges.map((m, i) => [m[0] + " " + m[1], i]));
    this.cache = new Map();
    this.enc = new TextEncoder();
  }

  words(text) {
    const clean = text.normalize("NFC").split(/\s+/u).filter(Boolean).join(" ").toLowerCase();
    return clean.match(WORD_RE) || [];
  }

  bpe(word) {
    if (this.cache.has(word)) return this.cache.get(word);
    let parts = Array.from(this.enc.encode(word), b => this.byte[b]);
    parts[parts.length - 1] += "</w>";
    while (parts.length > 1) {
      let best = Infinity, at = -1;
      for (let k = 0; k < parts.length - 1; k++) {
        const r = this.rank.get(parts[k] + " " + parts[k + 1]);
        if (r !== undefined && r < best) { best = r; at = k; }
      }
      if (at < 0) break;
      const a = parts[at], b = parts[at + 1], merged = [];
      for (let k = 0; k < parts.length; k++) {
        if (k < parts.length - 1 && parts[k] === a && parts[k + 1] === b) { merged.push(a + b); k++; }
        else merged.push(parts[k]);
      }
      parts = merged;
    }
    this.cache.set(word, parts);
    return parts;
  }

  // -> { ids: number[maxLen], mask: number[maxLen] }, padded with <|endoftext|>
  encode(text, maxLen = 20) {
    const toks = [];
    for (const w of this.words(text)) for (const p of this.bpe(w)) toks.push(this.ids.get(p) ?? EOT);
    const ids = [SOT, ...toks.slice(0, maxLen - 2), EOT];
    const mask = ids.map(() => 1);
    while (ids.length < maxLen) { ids.push(EOT); mask.push(0); }
    return { ids, mask };
  }
}

// Cosine noise schedule, shifted in log-SNR the way the models were trained.
export function alphasCumprod(T = 1000, shift = 0) {
  const f = t => Math.cos((t / T + 0.008) / 1.008 * Math.PI / 2) ** 2;
  const out = new Float64Array(T);
  let prod = 1;
  for (let i = 0; i < T; i++) {
    const beta = Math.min(0.999, Math.max(1e-5, 1 - f(i + 1) / f(i)));
    prod *= 1 - beta;
    let a = prod;
    if (shift) {
      a = Math.min(1 - 1e-6, Math.max(1e-6, a));
      a = 1 / (1 + Math.exp(-(Math.log(a / (1 - a)) + shift)));
    }
    out[i] = a;
  }
  return out;
}

export function ddimSteps(n, T = 1000) {
  n = Math.min(n, T);
  if (n === 1) return [T - 1];
  return Array.from({ length: n }, (_, i) => Math.round((T - 1) * (1 - i / (n - 1))));
}

// Seeded standard-normal noise (mulberry32 + Box-Muller).
export function randn(count, seed) {
  let s = seed >>> 0;
  const u = () => {
    s = (s + 0x6D2B79F5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const out = new Float32Array(count);
  for (let i = 0; i < count; i += 2) {
    const r = Math.sqrt(-2 * Math.log(1 - u())), a = 2 * Math.PI * u();
    out[i] = r * Math.cos(a);
    if (i + 1 < count) out[i + 1] = r * Math.sin(a);
  }
  return out;
}

export function decodePalette(b64) {
  const bin = atob(b64), out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export class PixelArt {
  // cfg: config.json; tokenizer: ClipTokenizer; clip / unet: ort.InferenceSession
  constructor(ort, cfg, tokenizer, clip, unet) {
    Object.assign(this, { ort, cfg, tok: tokenizer, clip, unet });
    this.abar = alphasCumprod(cfg.timesteps, cfg.logsnr_shift);
    this.palette = decodePalette(cfg.palette_b64);
  }

  async encode(prompt) {
    const L = this.cfg.max_len, { ids, mask } = this.tok.encode(prompt, L);
    const big = a => BigInt64Array.from(a, BigInt);
    const out = await this.clip.run({
      input_ids: new this.ort.Tensor("int64", big(ids), [1, L]),
      attention_mask: new this.ort.Tensor("int64", big(mask), [1, L]),
    });
    return { pooled: out.pooled.data, hidden: out.hidden.data, mask };
  }

  // -> Uint8Array of n*16*16*3 RGB bytes. onStep(done, total) reports progress.
  async sample(prompt, { n = 4, steps, cfg, seed = 0, snap = true, noise, onStep } = {}) {
    const C = this.cfg, L = C.max_len, D = 512, P = 3 * 16 * 16, ort = this.ort;
    steps = steps ?? C.steps;
    cfg = cfg ?? C.cfg;
    const { pooled, hidden, mask } = await this.encode(prompt);
    // batch = n prompted rows, then n "no prompt" rows (zeros, only token 0 visible)
    const y = new Float32Array(2 * n * D), ctx = new Float32Array(2 * n * L * D), m = new Uint8Array(2 * n * L);
    for (let i = 0; i < n; i++) {
      y.set(pooled, i * D);
      ctx.set(hidden, i * L * D);
      m.set(mask, i * L);
      m[(n + i) * L] = 1;
    }
    const yT = new ort.Tensor("float32", y, [2 * n, D]);
    const cT = new ort.Tensor("float32", ctx, [2 * n, L, D]);
    const mT = new ort.Tensor("bool", m, [2 * n, L]);
    let x = noise ? Float32Array.from(noise) : randn(n * P, seed);
    const ts = ddimSteps(steps, C.timesteps);
    for (let j = 0; j < ts.length; j++) {
      const t = ts[j], xx = new Float32Array(2 * n * P);
      xx.set(x, 0);
      xx.set(x, n * P);
      const out = await this.unet.run({
        x: new ort.Tensor("float32", xx, [2 * n, 3, 16, 16]),
        t: new ort.Tensor("int64", BigInt64Array.from({ length: 2 * n }, () => BigInt(t)), [2 * n]),
        y: yT, ctx: cT, mask: mT,
      });
      const e = out.eps.data;
      const aNow = this.abar[t], aNext = j + 1 < ts.length ? this.abar[ts[j + 1]] : 1;
      const sNow = Math.sqrt(aNow), nNow = Math.sqrt(1 - aNow), sNext = Math.sqrt(aNext), nNext = Math.sqrt(1 - aNext);
      const next = new Float32Array(n * P);
      for (let k = 0; k < n * P; k++) {
        const eps = e[n * P + k] + cfg * (e[k] - e[n * P + k]);
        const x0 = Math.min(1, Math.max(-1, (x[k] - nNow * eps) / sNow));
        next[k] = sNext * x0 + nNext * eps;
      }
      x = next;
      if (onStep) await onStep(j + 1, ts.length);
    }
    // CHW float in [-1,1] -> HWC bytes, snapped to the nearest palette colour
    const rgb = new Uint8Array(n * 256 * 3), pal = this.palette, np = pal.length / 3;
    for (let i = 0; i < n; i++) for (let p = 0; p < 256; p++) {
      const v = [0, 1, 2].map(c => Math.min(255, Math.max(0, (Math.min(1, Math.max(-1, x[i * P + c * 256 + p])) + 1) * 127.5)));
      let o = v.map(Math.round);
      if (snap) {
        let best = Infinity, at = 0;
        for (let q = 0; q < np; q++) {
          const d = (v[0] - pal[q * 3]) ** 2 + (v[1] - pal[q * 3 + 1]) ** 2 + (v[2] - pal[q * 3 + 2]) ** 2;
          if (d < best) { best = d; at = q; }
        }
        o = [pal[at * 3], pal[at * 3 + 1], pal[at * 3 + 2]];
      }
      rgb.set(o, (i * 256 + p) * 3);
    }
    return rgb;
  }
}
