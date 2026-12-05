// Checks web/pixelart.js against reference values written by scripts/42_test_web.py:
//   node scripts/web_test/test_pixelart.mjs <ref.json> <clip_merges.txt>
import { readFileSync } from "node:fs";
import { ClipTokenizer, alphasCumprod, ddimSteps, randn } from "../../web/pixelart.js";

const ref = JSON.parse(readFileSync(process.argv[2], "utf8"));
const tok = new ClipTokenizer(readFileSync(process.argv[3], "utf8"));
let fails = 0;
const check = (name, ok, detail) => { console.log(`${ok ? "PASS" : "FAIL"}  ${name}: ${detail}`); if (!ok) fails++; };

let bad = [];
ref.tokens.forEach(([text, ids, mask]) => {
  const got = tok.encode(text, ref.max_len);
  if (got.ids.join() !== ids.join() || got.mask.join() !== mask.join()) bad.push(text);
});
check("tokenizer ids", bad.length === 0, `${ref.tokens.length - bad.length}/${ref.tokens.length} prompts identical to Python`
  + (bad.length ? `; first mismatch ${JSON.stringify(bad[0])}` : ""));

const ab = alphasCumprod(ref.timesteps, ref.logsnr_shift);
let worst = 0;
ref.abar.forEach((v, i) => { worst = Math.max(worst, Math.abs(ab[i] - v) / v); });
check("noise schedule", worst < 1e-9, `max relative difference ${worst.toExponential(2)} over ${ref.abar.length} steps`);

let stepBad = 0;
for (const [n, steps] of Object.entries(ref.ddim)) if (ddimSteps(+n, ref.timesteps).join() !== steps.join()) stepBad++;
check("sampling steps", stepBad === 0, `${Object.keys(ref.ddim).length - stepBad}/${Object.keys(ref.ddim).length} step lists identical`);

const z = randn(200000, 42);
const mean = z.reduce((a, b) => a + b, 0) / z.length;
const sd = Math.sqrt(z.reduce((a, b) => a + (b - mean) ** 2, 0) / z.length);
check("noise generator", Math.abs(mean) < 0.01 && Math.abs(sd - 1) < 0.01 && randn(8, 42).join() === randn(8, 42).join(),
  `mean ${mean.toFixed(4)}, std ${sd.toFixed(4)}, same seed repeats`);

console.log(fails ? `\nFAILED: ${fails}` : "\nALL CHECKS PASSED");
process.exit(fails ? 1 : 0);
