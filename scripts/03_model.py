"""Stage 3: the model - a tiny U-Net denoiser for 16x16 RGB sprites.

Run directly for a smoke test (no training):
    python scripts/03_model.py

What this is: a diffusion model learns to undo noise. Given a noisy image and
the noise level, it predicts the noise that was added. Repeat 1000 times from
pure noise and a picture appears. The U-Net below is the "noise predictor".

Architecture tour (this is the part worth reading):
  time embedding   sinusoidal -> MLP: tells the net HOW noisy the input is
  class embedding  nn.Embedding: tells the net WHAT to draw (stage A)
  resblocks       the workhorses: norm -> silu -> conv -> +condition -> ...
  attention       at 8x8 and 4x4 so distant parts of a sprite coordinate
  down/up path    classic U: 16x16 -> 8x8 -> 4x4 -> back up, with skips

Knobs at the top change the parameter count - the script prints it, so you can
watch what each knob costs.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- knobs -----------------------------------------------------------------
BASE_CH = 64           # try 32 (blurry mush) or 128 (memorizes, slow)
CH_MULTS = (1, 2, 4)   # channels per level: 64 -> 128 -> 256
NUM_RES_BLOCKS = 2     # resblocks per level
ATTN_AT = (8, 4)       # resolutions that get self-attention
CLASS_DROPOUT = 0.1    # CFG: fraction of training where the class is hidden
EMBED_DIM = 256        # width of the time+class conditioning vector
# ----------------------------------------------------------------------------


def time_embedding(t, dim):
    """Sinusoidal 'clock' embedding of the noise level - same trick as Transformers."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(a), torch.sin(a)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, ch_in, ch_out, cond_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, ch_in)
        self.conv1 = nn.Conv2d(ch_in, ch_out, 3, padding=1)
        self.cond = nn.Linear(cond_dim, ch_out)          # condition enters here
        self.norm2 = nn.GroupNorm(8, ch_out)
        self.conv2 = nn.Conv2d(ch_out, ch_out, 3, padding=1)
        self.skip = nn.Conv2d(ch_in, ch_out, 1) if ch_in != ch_out else nn.Identity()

    def forward(self, x, cond):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.cond(cond)[:, :, None, None]        # add time+class info
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class Attention(nn.Module):
    def __init__(self, ch, heads=4, spatial=False):
        """spatial=True: pixels attend to pixels (what self-attention is for).
        spatial=False: the original layout, kept ONLY so checkpoints trained
        with it still load and behave the same - it has no transpose, so SDPA
        treats the channel axis as the sequence and mixes channels instead."""
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)
        self.heads = heads
        self.spatial = spatial

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).view(b, 3, self.heads, -1, h * w)
        q, k, v = qkv.unbind(1)                              # [B,heads,dh,HW]
        if self.spatial:                                     # SDPA wants [..., seq, dim]
            q, k, v = (a.transpose(-1, -2) for a in (q, k, v))   # [B,heads,HW,dh]
            out = F.scaled_dot_product_attention(q, k, v).transpose(-1, -2)
        else:
            out = F.scaled_dot_product_attention(q, k, v)    # legacy: over channels
        out = out.flatten(1, 2)
        out = out.view(b, c, h, w)
        return x + self.proj(out)                        # residual


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    """Predicts the noise eps from a noisy image x, noise level t, and class."""

    def __init__(self, num_classes, img_size=16, in_ch=3):
        super().__init__()
        self.num_classes = num_classes
        self.cond_mlp = nn.Sequential(
            nn.Linear(EMBED_DIM, EMBED_DIM), nn.SiLU(),
            nn.Linear(EMBED_DIM, EMBED_DIM))
        # one extra row past the real classes = "no class" (for CFG dropout)
        self.class_emb = nn.Embedding(num_classes + 1, EMBED_DIM)

        chs = [BASE_CH * m for m in CH_MULTS]            # e.g. [64,128,256]
        self.input_conv = nn.Conv2d(in_ch, chs[0], 3, padding=1)

        # Down path: resblocks (their outputs become the skips), optional
        # attention at small resolutions, then stride-2 downsample.
        self.down = nn.ModuleList()
        ch = chs[0]
        for lvl, target in enumerate(chs):
            for _ in range(NUM_RES_BLOCKS):
                self.down.append(ResBlock(ch, target, EMBED_DIM))
                ch = target
            if (img_size >> lvl) in ATTN_AT:
                self.down.append(Attention(ch))
            if lvl < len(chs) - 1:
                self.down.append(Downsample(ch))

        self.mid = nn.ModuleList([
            ResBlock(ch, ch, EMBED_DIM), Attention(ch), ResBlock(ch, ch, EMBED_DIM)])

        # Up path: mirror of down. Each resblock eats one skip from the matching
        # down level (concat doubles the channels, the conv brings them back).
        self.up = nn.ModuleList()
        for lvl in reversed(range(len(chs))):
            ch_here = chs[lvl]
            ch_below = chs[lvl + 1] if lvl < len(chs) - 1 else ch_here
            for i in range(NUM_RES_BLOCKS):
                self.up.append(ResBlock((ch_below if i == 0 else ch_here) + ch_here,
                                        ch_here, EMBED_DIM))
            if lvl > 0:
                self.up.append(Upsample(ch_here))
        self.output_conv = nn.Sequential(
            nn.GroupNorm(8, chs[0]), nn.SiLU(), nn.Conv2d(chs[0], in_ch, 3, padding=1))

    def condition(self, t, y):
        cond = time_embedding(t, EMBED_DIM) + self.class_emb(y)
        return self.cond_mlp(cond)

    def uncond_y(self, y):
        """The 'no condition' batch for CFG sampling - see 04.ddim_sample."""
        return torch.full_like(y, self.num_classes)

    def forward(self, x, t, y):
        cond = self.condition(t, y)
        h = self.input_conv(x)
        skips = []
        for block in self.down:
            h = block(h, cond) if isinstance(block, ResBlock) else block(h)
            if isinstance(block, ResBlock):
                skips.append(h)
        for block in self.mid:
            h = block(h, cond) if isinstance(block, ResBlock) else block(h)
        for block in self.up:
            if isinstance(block, ResBlock):
                h = torch.cat([h, skips.pop()], dim=1)
                h = block(h, cond)
            else:
                h = block(h)
        assert not skips, "skip connection bookkeeping broke"
        return self.output_conv(h)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Smoke test: build it, count it, run one noisy sprite through it.
    model = UNet(num_classes=256).to("cuda")
    print(f"parameters: {count_params(model):,}")
    x = torch.randn(4, 3, 16, 16, device="cuda")
    t = torch.randint(0, 1000, (4,), device="cuda")
    y = torch.randint(0, 257, (4,), device="cuda")
    out = model(x, t, y)
    print(f"forward ok: in {tuple(x.shape)} -> out {tuple(out.shape)}")
