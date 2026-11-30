# Copyright (c) ModelScope Contributors. All rights reserved.
"""D3 (GROUNDING_3D.md): PS3-style selective high resolution for the slow-fast CT encoder.

Opt-in (`--vision_3d_ps3 true`); nothing here is built or run otherwise. Per volume, per forward:

  1. SELECT   `SelectionHead` scores every LOW-RES merged token ("zoom here"); trained with a focal loss
              against the finding boxes (nodule / abnormality / CAC; anatomy excluded) via `boxes_to_token_mask`.
  2. PROPOSE  a FIXED K centres (`propose_centers`: GT-centred crops first during training, then score peaks
              with 3D NMS, then random fill) -> every rank always encodes K crops (uniform DDP/ZeRO graph).
  3. CROP     fixed-size native sub-volumes (`crop_origins`, `extract_crops`) from the int16 native HU volume,
              windowed + standardised with the LOW-RES volume's stats, upsampled `zoom`x in-plane.
  4. ENCODE   through the SAME `visual_3d.encoder`, positioned in the GLOBAL frame: `crop_vision_inputs`
              builds the tower's precomputed `position_ids` (2D RoPE, integer hi-res units) and bilinear
              pos-embed indices/weights sampled at the crop's fractional window of the full volume.
  5. INJECT   (optional, `--vision_3d_ps3_inject_layers`) at chosen vision blocks the crop queries also attend
              to DETACHED low-res hidden states of the matching low-res slab (`PS3Injector`), through a
              zero-initialised tanh gate -> starts as plain context-free crop encoding.
  6. The merged crop tokens are appended to that volume's SLOW tokens (cross-attention K/V).

The geometry helpers are pure tensor code (CPU-testable); the injector patches vision-attention instances
(never classes, never module paths -> checkpoint keys of the tower are unchanged).
"""
import math
import sys
import types
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

AIR_HU = -1024


# ============================================ config ============================================
@dataclass
class PS3Config:
    k: int = 8                                       # crops per volume (fixed)
    crop: Tuple[int, int, int] = (16, 96, 96)        # native (slices, px, px)
    zoom: float = 2.0                                # in-plane upsampling of the crop
    inject_layers: Tuple[int, ...] = ()              # vision blocks with low-res KV injection (() = off)
    jitter: float = 0.25                             # GT-centre jitter, fraction of the crop size
    gt_frac: float = 0.5                             # max fraction of K spent on GT-centred crops (training)
    sel_hidden: int = 512
    prior: float = 0.01                              # selection-head output bias init (focal-loss prior)
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    mask_dilate: int = 1                             # box -> token mask dilation (tokens)

    @property
    def out_dhw(self) -> Tuple[int, int, int]:
        return (int(self.crop[0]), int(round(self.crop[1] * self.zoom)), int(round(self.crop[2] * self.zoom)))

    def crop_tokens(self, patch_size: int, temporal_patch_size: int, merge_size: int) -> int:
        d, h, w = self.out_dhw
        u = patch_size * merge_size
        return (d // temporal_patch_size) * (h // u) * (w // u)

    def align(self, patch_size: int, temporal_patch_size: int, merge_size: int) -> Tuple[int, int, int]:
        """Native-px alignment of crop origins so crop tokens sit on the global hi-res merged-token lattice."""
        a = patch_size * merge_size / self.zoom
        a = int(a) if float(a).is_integer() and a >= 1 else 1
        return (int(temporal_patch_size), a, a)

    def validate(self, patch_size: int, temporal_patch_size: int, merge_size: int) -> None:
        u = patch_size * merge_size
        if self.k < 1:
            raise ValueError(f'ps3: k must be >= 1, got {self.k}')
        if self.crop[0] % temporal_patch_size:
            raise ValueError(f'ps3: crop depth {self.crop[0]} must be divisible by temporal_patch_size '
                             f'{temporal_patch_size}')
        for c in self.crop[1:]:
            z = c * self.zoom
            if not float(z).is_integer() or int(z) % u:
                raise ValueError(f'ps3: crop side {c} x zoom {self.zoom} = {z} must be an integer multiple of '
                                 f'patch*merge = {u}')

    @classmethod
    def from_string_args(cls, k=8, crop='16,96,96', zoom=2.0, inject_layers='', **kw) -> 'PS3Config':
        crop = tuple(int(x) for x in (crop.split(',') if isinstance(crop, str) else crop))
        if isinstance(inject_layers, str):
            inject_layers = tuple(int(x) for x in inject_layers.replace(' ', '').split(',') if x)
        return cls(k=int(k), crop=crop, zoom=float(zoom), inject_layers=tuple(inject_layers or ()), **kw)

    def to_dict(self) -> dict:
        return {'k': self.k, 'crop': list(self.crop), 'zoom': self.zoom, 'inject_layers': list(self.inject_layers)}


# ======================================== selection head ========================================
class SelectionHead(nn.Module):
    """2-layer MLP: low-res merged token (enc_dim) -> one "zoom here" logit. Bias = logit(prior)."""

    def __init__(self, in_dim: int, hidden: int = 512, prior: float = 0.01):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.normal_(self.net[-1].weight, std=1e-3)    # small, not zero: the hidden layer gets grad at step 0
        nn.init.constant_(self.net[-1].bias, math.log(prior / (1 - prior)))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.net(tokens).squeeze(-1)


def sigmoid_focal_loss(logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.25,
                       gamma: float = 2.0) -> torch.Tensor:
    """RetinaNet focal loss, summed and normalised by max(1, #positives)."""
    logits, targets = logits.float(), targets.float()
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    p_t = p * targets + (1 - p) * (1 - targets)
    loss = ce * (1 - p_t)**gamma
    if alpha >= 0:
        loss = loss * (alpha * targets + (1 - alpha) * (1 - targets))
    return loss.sum() / targets.sum().clamp(min=1.0)


# ======================================== region proposal ========================================
def propose_centers(scores: torch.Tensor, k: int, nms_radius: Sequence[int], forced: Optional[torch.Tensor] = None,
                    n_random: int = 0, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Exactly `k` DISTINCT token centres (k, 3) [z, y, x] on a (gt, gh, gw) score grid.

    Order: `forced` (GT centres, training) -> greedy score peaks with 3D NMS (a chosen centre suppresses every
    token within `nms_radius` per axis) until k - n_random -> `n_random` random unsuppressed tokens (generator)
    -> if candidates run out, the best not-yet-chosen tokens ignoring NMS. Deterministic when n_random == 0."""
    gt, gh, gw = scores.shape
    n_tok = gt * gh * gw
    rz, ry, rx = (int(r) for r in nms_radius)
    flat = scores.detach().float().flatten().cpu()
    alive = torch.ones(gt, gh, gw, dtype=torch.bool)
    taken = torch.zeros(n_tok, dtype=torch.bool)
    out: List[List[int]] = []

    def _take(z, y, x):
        out.append([z, y, x])
        taken[(z * gh + y) * gw + x] = True
        alive[max(0, z - rz):z + rz + 1, max(0, y - ry):y + ry + 1, max(0, x - rx):x + rx + 1] = False

    for z, y, x in (forced.long().tolist() if forced is not None else []):
        if len(out) >= k:
            break
        z, y, x = min(max(z, 0), gt - 1), min(max(y, 0), gh - 1), min(max(x, 0), gw - 1)
        if not taken[(z * gh + y) * gw + x]:
            _take(z, y, x)
    order = torch.argsort(flat, descending=True, stable=True)
    n_peaks = max(0, k - n_random)
    for i in order.tolist():
        if len(out) >= n_peaks:
            break
        z, r = divmod(i, gh * gw)
        y, x = divmod(r, gw)
        if alive[z, y, x]:
            _take(z, y, x)
    if len(out) < k and generator is not None:
        cand = torch.nonzero(alive.flatten() & ~taken).flatten()
        cand = cand[torch.randperm(cand.numel(), generator=generator)]
        for i in cand.tolist()[:k - len(out)]:
            z, r = divmod(i, gh * gw)
            y, x = divmod(r, gw)
            _take(z, y, x)
    for i in order.tolist():                       # exhausted: best remaining tokens (or repeats if n_tok < k)
        if len(out) >= k:
            break
        if not taken[i]:
            z, r = divmod(i, gh * gw)
            y, x = divmod(r, gw)
            _take(z, y, x)
    while len(out) < k:                            # volume has fewer tokens than k: repeat (still fixed K)
        out.append(list(out[len(out) % max(1, len(out))]) if out else [0, 0, 0])
    return torch.tensor(out[:k], dtype=torch.long)


def forced_token_centers(centers_norm: torch.Tensor, grid: Sequence[int], k: int):
    """Normalised (n, 3) (z, y, x) centres -> (token centres (m, 3) long, exact centres (m, 3)), keeping the first
    centre per grid token and at most k -- the same dedup `propose_centers(forced=...)` applies, so row j of the
    exact centres belongs to crop j."""
    g = torch.tensor([int(x) for x in grid])
    c = centers_norm.float().reshape(-1, 3).clamp(0, 1)
    t = torch.minimum((c * g.float()).long(), g - 1)
    keep, seen = [], set()
    for j, row in enumerate(t.tolist()):
        if tuple(row) not in seen and len(keep) < int(k):
            seen.add(tuple(row))
            keep.append(j)
    return t[keep], c[keep]


def tokens_to_norm(centers: torch.Tensor, grid: Sequence[int]) -> torch.Tensor:
    """Token indices (k, 3) -> normalised token-centre coordinates (k, 3) in [0, 1]."""
    g = torch.tensor([float(x) for x in grid])
    return (centers.float() + 0.5) / g


def crop_origins(centers_norm: torch.Tensor, native_dhw: Sequence[int], crop_dhw: Sequence[int],
                 align: Sequence[int] = (1, 1, 1)) -> torch.Tensor:
    """Native (z0, y0, x0) origins (k, 3) of fixed-size crops centred at `centers_norm` ([z, y, x] in [0,1]),
    snapped to `align` and clamped inside the volume (origin 0 when the volume is smaller than the crop)."""
    out = []
    for c in centers_norm.float().tolist():
        o = []
        for ax in range(3):
            n, s, a = int(native_dhw[ax]), int(crop_dhw[ax]), max(1, int(align[ax]))
            hi = max(0, (n - s) // a * a)
            v = int(round((c[ax] * n - s / 2) / a)) * a
            o.append(min(max(v, 0), hi))
        out.append(o)
    return torch.tensor(out, dtype=torch.long).view(-1, 3)


def window_box_norm(origins: torch.Tensor, crop_dhw: Sequence[int], native_dhw: Sequence[int]) -> torch.Tensor:
    """Crop windows as normalised boxes (k, 6) [z0, z1, x0, y0, x1, y1] (the GT box convention)."""
    D, H, W = (float(x) for x in native_dhw)
    cd, ch, cw = (float(x) for x in crop_dhw)
    o = origins.float()
    z0, y0, x0 = o[:, 0] / D, o[:, 1] / H, o[:, 2] / W
    return torch.stack([z0, (o[:, 0] + cd) / D, x0, y0, (o[:, 2] + cw) / W, (o[:, 1] + ch) / H], dim=1)


def selection_recall(gt_boxes: torch.Tensor, windows: torch.Tensor) -> Optional[float]:
    """Fraction of GT boxes lying entirely inside at least one selected window (None if no GT boxes)."""
    if gt_boxes is None or gt_boxes.numel() == 0:
        return None
    from swift.utils.ct_boxes import box_inside
    w = windows.tolist()
    hit = sum(any(box_inside(b, x) for x in w) for b in gt_boxes.tolist())
    return hit / gt_boxes.shape[0]


# =========================================== cropping ===========================================
def extract_crops(native: torch.Tensor, origins: torch.Tensor, crop_dhw: Sequence[int], out_dhw: Sequence[int],
                  windows: Sequence[str], stats: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Cut fixed-size crops from a native int16 HU volume (D, H, W) -> (k, T=out_d, C, out_h, out_w) float.
    Same per-voxel pipeline as `load_ct_volume` (resize HU -> window -> standardise with the LOW-RES volume's
    per-channel [mean, std] `stats` (C, 2)); voxels outside the volume are air (-1024 HU)."""
    from swift.utils.ct_windowing import build_windowed_volume
    cd, ch, cw = (int(x) for x in crop_dhw)
    D, H, W = native.shape
    pad = (0, max(0, cw - W), 0, max(0, ch - H), 0, max(0, cd - D))   # only needed if the volume < crop
    vol = native.float()
    if any(pad):
        vol = F.pad(vol, pad, value=float(AIR_HU))
    out = []
    for z0, y0, x0 in origins.long().tolist():
        c = vol[z0:z0 + cd, y0:y0 + ch, x0:x0 + cw]
        if tuple(c.shape) != (cd, ch, cw):                           # partial (origin past the padded edge)
            c = F.pad(c, (0, cw - c.shape[2], 0, ch - c.shape[1], 0, cd - c.shape[0]), value=float(AIR_HU))
        if tuple(out_dhw) != (cd, ch, cw):
            c = F.interpolate(c[None, None], size=tuple(int(x) for x in out_dhw), mode='trilinear',
                              align_corners=False)[0, 0]
        w = build_windowed_volume(c, list(windows))                  # (C, d, h, w)
        if stats is not None:
            st = stats.to(w.device, w.dtype)
            w = (w - st[:, 0, None, None, None]) / (st[:, 1, None, None, None] + 1e-5)
        out.append(w.permute(1, 0, 2, 3))                             # (T, C, h, w)
    return torch.stack(out, 0)


# ================================ global-frame vision positions =================================
def _merge_order(h: int, w: int, m: int) -> torch.Tensor:
    """Flat row-major index of each patch in the Qwen merge-block token order (same as vision_utils)."""
    h_idx = torch.arange(h).view(h // m, m)
    w_idx = torch.arange(w).view(w // m, m)
    return (h_idx[:, :, None, None] * w + w_idx[None, None, :, :]).transpose(1, 2).flatten()


def crop_vision_inputs(origins: torch.Tensor, crop_dhw: Sequence[int], native_dhw: Sequence[int], zoom: float,
                       patch_size: int, temporal_patch_size: int, merge_size: int, side: int):
    """Precomputed vision-tower kwargs placing each crop in the GLOBAL frame of its volume.

    Global hi-res frame: the whole native volume resized `zoom`x in-plane, patchified -> Hg = H*zoom/ps rows.
    Crop patch j sits at global row g = y0*zoom/ps + j. RoPE `position_ids` = (g_row, g_col) (rounded to int);
    the learned 48x48 pos-embed is sampled bilinearly at g * (side-1) / (Hg-1), exactly as the tower samples
    a full image of Hg rows -- so a full-volume crop at zoom == low-res scale reproduces the tower's own
    inputs. Returns (position_ids (N,2) long, bilinear_indices (4,N) long, bilinear_weights (4,N) float,
    grid_thw (k,3) long), concatenated over crops in `origins` order."""
    ps, tps, m = int(patch_size), int(temporal_patch_size), int(merge_size)
    cd, ch, cw = (int(x) for x in crop_dhw)
    hp, wp = int(round(ch * zoom)) // ps, int(round(cw * zoom)) // ps
    tg = cd // tps
    _, H, W = (float(x) for x in native_dhw)
    Hg, Wg = H * zoom / ps, W * zoom / ps
    reorder = _merge_order(hp, wp, m)
    pos, idx, wts, grids = [], [], [], []
    for _z0, y0, x0 in origins.long().tolist():
        rows = y0 * zoom / ps + torch.arange(hp, dtype=torch.float64)
        cols = x0 * zoom / ps + torch.arange(wp, dtype=torch.float64)
        r_int, c_int = torch.round(rows).long(), torch.round(cols).long()
        rp = r_int[:, None].expand(hp, wp).flatten()[reorder]
        cp = c_int[None, :].expand(hp, wp).flatten()[reorder]
        pos.append(torch.stack([rp, cp], -1).repeat(tg, 1))
        hgrid = (rows * (side - 1) / (Hg - 1) if Hg > 1 else rows * 0).float()
        wgrid = (cols * (side - 1) / (Wg - 1) if Wg > 1 else cols * 0).float()
        hgrid, wgrid = hgrid.clamp(0, side - 1), wgrid.clamp(0, side - 1)
        hf, wf = hgrid.int(), wgrid.int()
        hc, wc = (hf + 1).clamp(max=side - 1), (wf + 1).clamp(max=side - 1)
        hfr, wfr = hgrid - hf, wgrid - wf
        corners = [(hf[:, None] * side + wf[None, :]), (hf[:, None] * side + wc[None, :]),
                   (hc[:, None] * side + wf[None, :]), (hc[:, None] * side + wc[None, :])]
        cw_ = [((1 - hfr)[:, None] * (1 - wfr)[None, :]), ((1 - hfr)[:, None] * wfr[None, :]),
               (hfr[:, None] * (1 - wfr)[None, :]), (hfr[:, None] * wfr[None, :])]
        idx.append(torch.stack([c.flatten()[reorder] for c in corners]).repeat(1, tg))
        wts.append(torch.stack([c.flatten()[reorder] for c in cw_]).repeat(1, tg))
        grids.append([tg, hp, wp])
    return (torch.cat(pos, 0), torch.cat(idx, 1).long(), torch.cat(wts, 1), torch.tensor(grids, dtype=torch.long))


# ===================================== low-res KV injection =====================================
class PS3Context:
    """Per-forward holder for low-res hidden states captured at the injection layers: the attn input, detached
    (stop-gradient) and mean-pooled per merge block (m*m consecutive tokens) -> 4x less memory than raw."""

    def __init__(self, layers: Sequence[int], merge_size: int = 2):
        self.layers = tuple(int(x) for x in layers)
        self.m2 = int(merge_size)**2
        self.captured: Dict[int, torch.Tensor] = {}

    def store(self, layer: int, hidden: torch.Tensor) -> None:
        h = hidden.detach().view(-1, self.m2, hidden.shape[-1]).mean(1)
        self.captured[layer] = torch.cat([self.captured[layer], h], 0) if layer in self.captured else h


class PS3InjectContext:
    """Per-crop-forward injection inputs: per layer padded context tokens (S, Lk, dim) for each of the S crop
    slabs, a key mask (S, Lk), the context RoPE cos/sin (S, Lk, hd), and the per-slab query length Lq."""

    def __init__(self, layers, ctx, mask, cos, sin, lq, gates):
        self.layers, self.ctx, self.mask, self.cos, self.sin, self.lq, self.gates = layers, ctx, mask, cos, sin, lq, gates


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(x, cos, sin):
    """Qwen vision RoPE (x (..., L, H, hd), cos/sin (..., L, hd)) in float32, like apply_rotary_pos_emb_vision."""
    dt = x.dtype
    x = x.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    return (x * cos + _rotate_half(x) * sin).to(dt)


class PS3Injector(nn.Module):
    """Low-res KV injection into a Qwen-VL vision tower's attention (PS3, phase 2).

    Every block's `attn` gets an INSTANCE-level forward wrapper that (a) pops the `ps3_capture` / `ps3_inject`
    kwargs (so they never reach the attention kernel), (b) on a capture pass stores the attn input (= norm1(h),
    detached) at the injection layers, and (c) on an inject pass adds
        tanh(gate_L) * attn.proj( SDPA(q_crop, k_ctx, v_ctx) )
    using the block's OWN qkv/proj weights, crop queries rotated at their global hi-res positions and context
    keys rotated at their low-res positions scaled into hi-res units. gate_L is zero-initialised -> identity.
    The contexts travel as forward kwargs, so gradient-checkpoint recomputation sees exactly the same inputs.
    Only the gates are parameters (saved as `ps3_injector.gates.*`); the tower is referenced, not owned."""

    def __init__(self, tower: nn.Module, layers: Sequence[int]):
        super().__init__()
        self.layers = tuple(int(x) for x in layers)
        n = len(tower.blocks)
        bad = [i for i in self.layers if not 0 <= i < n]
        if bad:
            raise ValueError(f'ps3: inject layers {bad} out of range for a {n}-block vision tower')
        p = next(tower.parameters())
        self.gates = nn.ParameterList([nn.Parameter(torch.zeros(1, device=p.device, dtype=p.dtype))
                                       for _ in self.layers])
        object.__setattr__(self, '_tower', tower)                    # not a submodule (no duplicate params)
        self.install()

    @property
    def tower(self):
        return self._tower

    def gate_for(self, layer: int) -> nn.Parameter:
        return self.gates[self.layers.index(layer)]

    def install(self) -> None:
        inj = self
        for i, blk in enumerate(self.tower.blocks):
            attn = blk.attn
            if getattr(attn, '_ps3_patched', False):
                continue
            orig = type(attn).forward

            def fwd(self_attn, hidden_states, *args, _orig=orig, _layer=i, **kwargs):
                cap = kwargs.pop('ps3_capture', None)
                ctx = kwargs.pop('ps3_inject', None)
                out = _orig(self_attn, hidden_states, *args, **kwargs)
                if cap is not None and _layer in cap.layers:
                    cap.store(_layer, hidden_states)
                if ctx is not None and _layer in ctx.layers:
                    pe = kwargs.get('position_embeddings')
                    if pe is None and len(args) >= 3:
                        pe = args[2]
                    out = out + inj._inject(self_attn, _layer, hidden_states, pe, ctx)
                return out

            attn.forward = types.MethodType(fwd, attn)
            attn._ps3_patched = True

    def uninstall(self) -> None:
        for blk in self.tower.blocks:
            if getattr(blk.attn, '_ps3_patched', False):
                del blk.attn.forward
                del blk.attn._ps3_patched

    def _inject(self, attn, layer, x, position_embeddings, ctx: PS3InjectContext):
        nh = attn.num_heads
        N, dim = x.shape
        hd = dim // nh
        S, lq = ctx.mask.shape[0], ctx.lq
        if N != S * lq:
            raise ValueError(f'ps3 inject: {N} crop tokens != {S} slabs x {lq} tokens')
        q = attn.qkv(x).view(N, 3, nh, hd)[:, 0]                              # (N, nh, hd)
        cos, sin = position_embeddings
        q = _apply_rope(q, cos, sin).view(S, lq, nh, hd).transpose(1, 2)    # (S, nh, Lq, hd)
        c = ctx.ctx[layer].to(x.dtype)                                        # (S, Lk, dim)
        kv = attn.qkv(c).view(S, c.shape[1], 3, nh, hd)
        k = _apply_rope(kv[:, :, 1], ctx.cos, ctx.sin).transpose(1, 2)       # (S, nh, Lk, hd)
        v = kv[:, :, 2].transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=ctx.mask[:, None, None, :])
        o = o.transpose(1, 2).reshape(N, dim)
        return torch.tanh(self.gate_for(layer)).to(x.dtype) * attn.proj(o)

    @torch.no_grad()
    def _ctx_positions(self, h: int, w: int, m: int, scale, device):
        """Pooled (merge-block) low-res token centres in hi-res units -> RoPE cos/sin (h*w/m^2, hd)."""
        by, bx = torch.meshgrid(torch.arange(h // m), torch.arange(w // m), indexing='ij')
        r = (by.flatten().double() * m + (m - 1) / 2) * float(scale[0])
        c = (bx.flatten().double() * m + (m - 1) / 2) * float(scale[1])
        emb = self.tower.rotary_pos_emb(torch.stack([r, c], -1).float().to(device))
        emb = torch.cat((emb, emb), dim=-1)
        return emb.cos(), emb.sin()

    def build_context(self, cap: PS3Context, lowres_grids: torch.Tensor, crop_grids: torch.Tensor,
                      crop_volume_idx: Sequence[int], crop_slab_lowres: Sequence[Sequence[int]],
                      lowres_scale: Sequence[Tuple[float, float]]) -> PS3InjectContext:
        """Assemble the injection context for a crop pass.

        lowres_grids (n_vol, 3) pre-merge (t, h, w) of the captured low-res pass; crop_grids (n_crop, 3);
        crop_volume_idx[i] = low-res volume of crop i; crop_slab_lowres[i][s] = low-res slab feeding crop i's
        slab s; lowres_scale[v] = (rows, cols) hi-res units per low-res patch unit for volume v.
        Each crop slab's context = that low-res slab's tokens, mean-pooled per 2x2 merge block (at capture)."""
        m = int(round(cap.m2**0.5))
        lg = lowres_grids.tolist()
        offsets = [0]                                                 # in POOLED (merge-block) units
        for t, h, w in lg:
            offsets.append(offsets[-1] + t * h * w // (m * m))
        slabs = []                                                    # (volume, lowres slab) per crop slab
        for i, (t, h, w) in enumerate(crop_grids.tolist()):
            sl = list(crop_slab_lowres[i])
            if len(sl) != t:
                raise ValueError(f'ps3: crop {i} has {t} slabs but {len(sl)} low-res slab ids')
            slabs += [(int(crop_volume_idx[i]), int(s)) for s in sl]
        lq = int(crop_grids[0, 1] * crop_grids[0, 2])
        lk = max(lg[v][1] * lg[v][2] // (m * m) for v, _ in slabs)
        S = len(slabs)
        any_l = self.layers[0]
        ref = cap.captured[any_l]
        dev = ref.device
        mask = torch.zeros(S, lk, dtype=torch.bool, device=dev)
        hd = ref.shape[1] // self.tower.blocks[any_l].attn.num_heads
        cos = torch.zeros(S, lk, hd, device=dev)
        sin = torch.zeros(S, lk, hd, device=dev)
        cache = {}
        for j, (v, s) in enumerate(slabs):
            t, h, w = lg[v]
            n = h * w // (m * m)
            mask[j, :n] = True
            if v not in cache:
                cache[v] = self._ctx_positions(h, w, m, lowres_scale[v], dev)
            cos[j, :n], sin[j, :n] = cache[v]
        ctx = {}
        for L in self.layers:
            hid = cap.captured[L]
            buf = hid.new_zeros(S, lk, hid.shape[1])
            for j, (v, s) in enumerate(slabs):
                t, h, w = lg[v]
                n = h * w // (m * m)
                a = offsets[v] + min(max(s, 0), t - 1) * n
                buf[j, :n] = hid[a:a + n]
            ctx[L] = buf
        return PS3InjectContext(self.layers, ctx, mask, cos, sin, lq, None)
