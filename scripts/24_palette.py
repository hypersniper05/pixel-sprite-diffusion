"""Build a global color palette from the atlas sprites, for palette-snap inference.

Real sprites are quantized: each uses a handful of exact colors. Our model's
continuous outputs land BETWEEN those colors - that is the speckle. Snapping
every generated pixel to the nearest palette color forces it onto a color that
exists in the data (the fix pixel-forge and other pixel-art projects use).

Pixel-art colors are quantized, so we cluster the UNIQUE colors weighted by
their frequency - exact and far cheaper than clustering raw pixels.

    python scripts/24_palette.py --k 64

Saves data/palette_k64.pt: {"palette": [k,3] uint8, "coverage": {...}}
"""
import argparse
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=64, help="number of palette colors")
ap.add_argument("--n-sprites", type=int, default=50000, help="sprites to sample for fitting")
ap.add_argument("--device", default="cuda:0", help="device for the coverage check")
args = ap.parse_args()

print("loading sprites_all_uint8.pt ...")
all_sprites = torch.load("data/sprites_all_uint8.pt", map_location="cpu")  # [N,3,16,16] uint8

g = torch.Generator().manual_seed(0)
fit_idx = torch.randint(0, all_sprites.shape[0], (args.n_sprites,), generator=g)
pix = all_sprites[fit_idx].permute(0, 2, 3, 1).reshape(-1, 3)
colors, counts = torch.unique(pix, dim=0, return_counts=True)  # [U,3] uint8, [U]
print(f"{colors.shape[0]} unique colors in {args.n_sprites} sprites")

# weighted k-means++ init, then weighted Lloyd - on CPU, exact over unique colors
# --k 0 skips clustering entirely: the palette IS the real colors that exist in the data
if args.k == 0:
    c = colors.float()
else:
    rng = np.random.default_rng(0)
    d = colors.float()
    first = int(rng.integers(len(d)))
    c = [d[first]]
    for _ in range(args.k - 1):
        d2 = (torch.cdist(d, torch.stack(c)).min(1).values ** 2) * counts.double()
        p = (d2 / d2.sum()).numpy()
        c.append(d[int(rng.choice(len(d), p=p))])
    c = torch.stack(c)
    for _ in range(25):
        a = torch.cdist(d, c).argmin(1)
        sums = torch.zeros(args.k, 3).index_add_(0, a, d * counts[:, None].float())
        tot = torch.zeros(args.k).index_add_(0, a, counts.float())
        c = sums / tot.clamp(min=1)[:, None]

# coverage on held-out sprites: how close is every real pixel to the palette?
hold_idx = torch.randint(0, all_sprites.shape[0], (2000,), generator=g)
hold = all_sprites[hold_idx].permute(0, 2, 3, 1).reshape(-1, 3).float().to(args.device)
cf = c.to(args.device)
dist = torch.cat([torch.cdist(hold[i:i + 65536], cf).min(1).values
                  for i in range(0, hold.shape[0], 65536)])
q = dist.quantile(torch.tensor([0.5, 0.9, 0.99], device=dist.device)).tolist()
cov = {"mean": dist.mean().item(), "p50": q[0], "p90": q[1], "p99": q[2],
       "frac_within_8": (dist < 8).float().mean().item()}

name = "full" if args.k == 0 else str(args.k)
out = {"palette": c.clamp(0, 255).to(torch.uint8), "k": args.k, "coverage": cov}
path = f"data/palette_{name}.pt"
torch.save(out, path)
print(f"saved {path}")
print(f"coverage on held-out sprites: mean dist {cov['mean']:.2f} | "
      f"p50 {cov['p50']:.2f} p90 {cov['p90']:.2f} p99 {cov['p99']:.2f} | "
      f"{cov['frac_within_8']*100:.1f}% of pixels within 8/255 of a palette color")
