"""Stage C model: the U-Net now ATTENDS to every prompt token.

    python scripts/13_model_crossattn.py

Stage B saw one pooled vector per caption - "red dragon egg" collapsed to a
single point, so "red" could never bind to "egg". Here the U-Net gets the
full token sequence and every spatial position can ask every token "what
should I draw here?" - the same cross-attention idea as a Transformer
decoder. This is the last big architecture lesson of the curriculum.

Two conditioning paths, on purpose:
  pooled vector -> cond_mlp  (global "what", same as Stage B, keeps CFG)
  token sequence -> cross-attention blocks (per-token "where what")

The building blocks are reused from 03; only the wiring and the new
CrossAttention module are new.
"""
import importlib.util
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


m03 = _load("m03", "03_model.py")
TEXT_DIM = 512
CTX_HEADS = 4


class CrossAttention(nn.Module):
    """Image positions (queries) attend to prompt tokens (keys/values)."""

    def __init__(self, ch, ctx_dim=TEXT_DIM, heads=CTX_HEADS):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.q = nn.Conv2d(ch, ch, 1)
        self.k = nn.Linear(ctx_dim, ch)
        self.v = nn.Linear(ctx_dim, ch)
        self.proj = nn.Conv2d(ch, ch, 1)
        self.heads = heads

    def forward(self, x, ctx, ctx_mask):
        b, c, h, w = x.shape
        dh = c // self.heads
        q = self.q(self.norm(x)).view(b, self.heads, dh, h * w).transpose(2, 3)
        kv_shape = (b, -1, self.heads, dh)
        k = self.k(ctx).view(*kv_shape).transpose(1, 2)      # [B,heads,L,dh]
        v = self.v(ctx).view(*kv_shape).transpose(1, 2)
        # bool mask: True = participate. Padding tokens are hidden.
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=ctx_mask[:, None, None, :])
        out = out.transpose(1, 2).flatten(1, 2).view(b, c, h, w)
        return x + self.proj(out)                             # residual


class UNetCrossAttn(nn.Module):
    """Predicts noise eps from (noisy image, noise level, pooled vector, tokens)."""

    def __init__(self, img_size=16, in_ch=3, base_ch=None, ch_mults=None,
                 num_res=None, embed=None, spatial_attn=False, attn_res=None,
                 up_attn=False):
        """Model size is data, not code: small/medium/large pass different
        (base_ch, ch_mults, num_res, embed). Defaults = the original small.
        The chosen cfg is stored so checkpoints can rebuild themselves."""
        super().__init__()
        base_ch = base_ch or m03.BASE_CH
        ch_mults = tuple(ch_mults) if ch_mults else tuple(m03.CH_MULTS)
        num_res = num_res or m03.NUM_RES_BLOCKS
        embed = embed or m03.EMBED_DIM
        self.cfg = dict(base_ch=base_ch, ch_mults=ch_mults, num_res=num_res, embed=embed)
        # self-attention flavour (see m03.Attention). The key is stored only
        # when True, so checkpoints from before the fix keep their exact cfg
        # and rebuild with the layout they were trained on.
        if spatial_attn:
            self.cfg["spatial_attn"] = True
        # where pixels can look at each other. Original layout: 8x8 and 4x4 on
        # the way DOWN only - nothing at full 16x16 and nothing on the way up,
        # so the layers that draw the final pixels never saw the whole sprite.
        # Both keys are stored only when set (old checkpoints rebuild as-is).
        attn_res = tuple(attn_res) if attn_res else tuple(m03.ATTN_AT)
        if attn_res != tuple(m03.ATTN_AT):
            self.cfg["attn_res"] = attn_res
        if up_attn:
            self.cfg["up_attn"] = True

        self.cond_mlp = nn.Sequential(
            nn.Linear(embed, embed), nn.SiLU(),
            nn.Linear(embed, embed))
        self.text_proj = nn.Linear(TEXT_DIM, embed)           # pooled path (as Stage B)

        chs = [base_ch * m for m in ch_mults]
        self.input_conv = nn.Conv2d(in_ch, chs[0], 3, padding=1)

        self.down = nn.ModuleList()
        ch = chs[0]
        for lvl, target in enumerate(chs):
            for _ in range(num_res):
                self.down.append(m03.ResBlock(ch, target, embed))
                ch = target
            self.down.append(CrossAttention(ch))               # NEW: per level
            if (img_size >> lvl) in attn_res:
                self.down.append(m03.Attention(ch, spatial=spatial_attn))
            if lvl < len(chs) - 1:
                self.down.append(m03.Downsample(ch))

        self.mid = nn.ModuleList([m03.ResBlock(ch, ch, embed),
                                  m03.Attention(ch, spatial=spatial_attn),
                                  CrossAttention(ch),          # NEW
                                  m03.ResBlock(ch, ch, embed)])

        self.up = nn.ModuleList()
        for lvl in reversed(range(len(chs))):
            ch_here = chs[lvl]
            ch_below = chs[lvl + 1] if lvl < len(chs) - 1 else ch_here
            for i in range(num_res):
                self.up.append(m03.ResBlock((ch_below if i == 0 else ch_here) + ch_here,
                                           ch_here, embed))
            self.up.append(CrossAttention(ch_here))            # NEW
            if up_attn and (img_size >> lvl) in attn_res:
                self.up.append(m03.Attention(ch_here, spatial=spatial_attn))
            if lvl > 0:
                self.up.append(m03.Upsample(ch_here))
        self.output_conv = nn.Sequential(
            nn.GroupNorm(8, chs[0]), nn.SiLU(), nn.Conv2d(chs[0], in_ch, 3, padding=1))

    def condition(self, t, y):
        # width = THIS model's embed, not the 03 constant (small ran only
        # because its embed happened to equal 256; medium 384 crashed here)
        return self.cond_mlp(m03.time_embedding(t, self.cfg["embed"]) + self.text_proj(y))

    def forward(self, x, t, y, ctx, ctx_mask):
        cond = self.condition(t, y)
        h = self.input_conv(x)
        skips = []
        for block in self.down:
            if isinstance(block, m03.ResBlock):
                h = block(h, cond)
                skips.append(h)
            elif isinstance(block, CrossAttention):
                h = block(h, ctx, ctx_mask)
            else:
                h = block(h)
        for block in self.mid:
            if isinstance(block, m03.ResBlock):
                h = block(h, cond)
            elif isinstance(block, CrossAttention):
                h = block(h, ctx, ctx_mask)
            else:
                h = block(h)
        for block in self.up:
            if isinstance(block, m03.ResBlock):
                h = torch.cat([h, skips.pop()], dim=1)
                h = block(h, cond)
            elif isinstance(block, CrossAttention):
                h = block(h, ctx, ctx_mask)
            else:
                h = block(h)
        assert not skips, "skip connection bookkeeping broke"
        return self.output_conv(h)

    @staticmethod
    def uncond_batch(y, ctx, ctx_mask):
        """The CFG 'no prompt' batch: zero vectors, only token 0 visible.

        Attending to an all-zero sequence would make softmax NaN; keeping the
        first position visible gives the model a consistent learned 'nothing'
        signal instead.
        """
        m = torch.zeros_like(ctx_mask)
        m[:, 0] = True
        return torch.zeros_like(y), torch.zeros_like(ctx), m


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = UNetCrossAttn().to("cuda")
    print(f"parameters: {count_params(model):,}")
    x = torch.randn(4, 3, 16, 16, device="cuda")
    t = torch.randint(0, 1000, (4,), device="cuda")
    y = torch.randn(4, TEXT_DIM, device="cuda")
    ctx = torch.randn(4, 20, TEXT_DIM, device="cuda")
    mask = torch.zeros(4, 20, dtype=torch.bool, device="cuda")
    mask[:, :8] = True
    out = model(x, t, y, ctx, mask)
    print(f"forward ok: in {tuple(x.shape)} -> out {tuple(out.shape)}")
    y0, c0, m0 = model.uncond_batch(y, ctx, mask)
    out_u = model(x, t, y0, c0, m0)
    print(f"unconditional path ok: {tuple(out_u.shape)}, finite: {out_u.isfinite().all().item()}")
