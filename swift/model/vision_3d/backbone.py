# Copyright (c) ModelScope Contributors. All rights reserved.
"""`Vision3DBackbone`: wraps an extracted/converted vision tower + a projector into the LLM subspace.

The wrapper exposes a uniform contract regardless of the underlying encoder:
  * `forward(pixel_values_volumes, grid=None) -> (n_vol * max_tokens, llm_hidden_size)` token features;
  * `num_tokens(grid)` so the template can expand exactly the right number of <video> placeholders.

An optional `adapter` (callable) handles encoders whose `forward` is non-standard (e.g. Atlas/Pillar0,
which takes a `{modality: tensor}` dict and pools to a global vector — the adapter taps the pre-pool
token features instead). When `adapter is None`, a best-effort generic path is used.
"""
from typing import Callable, Optional

import torch
import torch.nn as nn


def grid_token_coords(grid, device=None) -> torch.Tensor:
    """Normalised (z, y, x) centres (M, 3) of a (gt, gh, gw) merged-token grid, in gt-major token order."""
    gt, gh, gw = (int(x) for x in grid)
    z, y, x = torch.meshgrid(torch.arange(gt, device=device), torch.arange(gh, device=device),
                             torch.arange(gw, device=device), indexing='ij')
    c = torch.stack([(z + 0.5) / gt, (y + 0.5) / gh, (x + 0.5) / gw], dim=-1)
    return c.reshape(-1, 3).float()


def crop_token_coords(origins: torch.Tensor, crop_dhw, native_dhw, zoom: float, patch_size: int,
                      temporal_patch_size: int, merge_size: int, device=None) -> torch.Tensor:
    """Normalised GLOBAL (z, y, x) centres (K * crop_tokens, 3) of PS3 crop merged tokens, in the order the
    encoder emits them (crop-major, then gt-major within a crop). A merged crop token spans tps native slices
    and (merge*patch/zoom) native px; coordinates are fractions of the native volume, clamped to [0, 1]."""
    cd, ch, cw = (int(x) for x in crop_dhw)
    D, H, W = (float(x) for x in native_dhw)
    u = merge_size * patch_size / zoom                                    # native px per merged crop token
    tg, hm, wm = cd // temporal_patch_size, int(round(ch * zoom)) // (patch_size * merge_size), \
        int(round(cw * zoom)) // (patch_size * merge_size)
    local = grid_token_coords((tg, hm, wm), device=device) * torch.tensor([tg * temporal_patch_size, hm * u, wm * u],
                                                                         device=device)
    out = []
    for z0, y0, x0 in origins.long().tolist():
        c = (local + torch.tensor([z0, y0, x0], device=device, dtype=torch.float)) / torch.tensor([D, H, W],
                                                                                                device=device)
        out.append(c.clamp(0, 1))
    return torch.cat(out, 0)


def grid_token_half(grid, n: int, device=None) -> torch.Tensor:
    """(n, 3) normalised (z, y, x) HALF-extents of the merged tokens of a (gt, gh, gw) grid (all equal)."""
    gt, gh, gw = (int(x) for x in grid)
    return torch.tensor([0.5 / gt, 0.5 / gh, 0.5 / gw], device=device).expand(int(n), 3)


def crop_token_half(n: int, native_dhw, zoom: float, patch_size: int, temporal_patch_size: int, merge_size: int,
                    device=None) -> torch.Tensor:
    """(n, 3) normalised (z, y, x) HALF-extents of PS3 crop merged tokens (tps native slices x u native px,
    u = merge*patch/zoom), as fractions of the native volume -- same frame as `crop_token_coords`."""
    D, H, W = (float(x) for x in native_dhw)
    u = merge_size * patch_size / zoom
    return torch.tensor([temporal_patch_size / (2 * D), u / (2 * H), u / (2 * W)], device=device).expand(int(n), 3)


def pool_tokens_to(feats: torch.Tensor, n_tokens: int) -> torch.Tensor:
    """Adaptive-average-pool a (M, dim) token sequence to exactly `n_tokens` tokens (no-op if already M)."""
    if feats.shape[0] == n_tokens:
        return feats
    pooled = torch.nn.functional.adaptive_avg_pool1d(
        feats.transpose(0, 1).unsqueeze(0).float(), n_tokens).squeeze(0).transpose(0, 1)
    return pooled.to(feats.dtype)


class Vision3DBackbone(nn.Module):

    def __init__(self,
                 encoder: nn.Module,
                 *,
                 encoder_dim: int,
                 llm_hidden_size: int,
                 max_tokens: Optional[int] = None,
                 adapter: Optional[Callable] = None,
                 resampler: Optional[nn.Module] = None,
                 variable_tokens: bool = False,
                 slowfast: bool = False,
                 fast_grid: tuple = (4, 8, 8),
                 fast_pool: str = 'avgmax',
                 slow_max_tokens: int = 4096,
                 ps3=None,
                 ps3_windows=None):
        super().__init__()
        self.encoder = encoder
        self.encoder_dim = encoder_dim
        self.llm_hidden_size = llm_hidden_size
        self.max_tokens = max_tokens
        # variable_tokens: emit each volume's NATIVE (variable) token count (<= max_tokens) instead of a
        # fixed budget -> no pooling, no resampler; the projector maps each token to llm space.
        self.variable_tokens = variable_tokens
        self.adapter = adapter
        # Token aggregator + projector into LLM space. Either:
        #  * `resampler` (Perceiver): learned latent queries cross-attend to the encoder tokens and map
        #    encoder_dim -> llm_hidden_size, emitting exactly max_tokens tokens (replaces proj + mean-pool); or
        #  * `proj` (default): a 2-layer MLP applied after a blind mean-pool to max_tokens.
        self.resampler = resampler
        self.proj = nn.Sequential(
            nn.Linear(encoder_dim, llm_hidden_size),
            nn.GELU(),
            nn.Linear(llm_hidden_size, llm_hidden_size),
        )
        # --- Slow-Fast (opt-in). FAST tokens: 3D avg+max pool -> proj_fast into <video>. SLOW tokens: full
        # encoder tokens stashed per-forward for the LLM cross-attention (wired in a later step). Everything
        # here is None/off unless `slowfast` is True, so the default forward path is byte-identical. ---
        self.slowfast = bool(slowfast)
        self.fast_grid = tuple(int(x) for x in fast_grid)
        self.fast_pool = str(fast_pool)
        self.slow_max_tokens = int(slow_max_tokens)
        # 26-Nov `--vision_3d_slow_source`: 'merged' (default) or 'stage1' (set by attach; needs a TwoStageMerger
        # encoder). slow_r = in-plane density factor of the slow grid vs the merged grid (1 = merged).
        self.slow_source = 'merged'
        self.slow_r = 1
        self.proj_fast = None
        if self.slowfast:
            from .slowfast import build_proj_fast, fast_out_dim
            self.proj_fast = build_proj_fast(fast_out_dim(encoder_dim, self.fast_pool), llm_hidden_size)
        self._slow_tokens = None  # list[(M_i, enc_dim)] stashed per forward when slowfast + training/infer
        self._slow_coords = None  # B2: list[(M_i, 3)] normalised (z,y,x) per slow token (None unless crossattn_pos)
        self._slow_half = None    # box head: list[(M_i, 3)] normalised half-extent per slow token (same order)
        # Optional box head (`--vision_3d_box_head`), set by attach; None = off (no modules, no compute).
        self.box_head = None
        # Pre-projector tokens stashed per training forward for the VICReg rank-reg loss (the trainer reads
        # this iff --vision_3d_rankreg_lambda>0). They are already in the autograd graph, so this is free.
        self._rankreg_feats = None
        # Auxiliary ML-Decoder grounding head (set by attach_vision_3d_encoder when lambda>0). During
        # training the variable-path forward stashes the PRE-projector per-volume tokens in `_aux_feats`
        # for the template to run the head + ASL loss on. Defaults keep the head fully off/no-op.
        self.aux_head = None
        self.aux_lambda = 0.0
        self.aux_table = None
        self._aux_feats = None
        # --- PS3 selective high-res (D3, opt-in; slow-fast only). Off -> no modules, no state, no compute. ---
        self.ps3 = None
        self.ps3_extra_tokens = 0
        if ps3 is not None:
            if not self.slowfast:
                raise ValueError('vision_3d ps3 requires slow-fast (crop tokens join the slow cross-attn K/V).')
            from .ps3 import PS3Injector, SelectionHead
            ad = adapter
            geo = (getattr(ad, 'patch_size', 16), getattr(ad, 'temporal_patch_size', 2), getattr(ad, 'merge_size', 2))
            ps3.validate(*geo)
            self.ps3 = ps3
            self.ps3_windows = list(ps3_windows or ['full_range'])
            self.ps3_sel_head = SelectionHead(encoder_dim, hidden=ps3.sel_hidden, prior=ps3.prior)
            # crop tokens are APPENDED to each volume's slow tokens; the slow cap is raised by this much so
            # they are never truncated (see Volume3DTemplateMixin._stash_slow_tokens).
            self.ps3_extra_tokens = ps3.k * ps3.crop_tokens(*geo)
            self.ps3_injector = PS3Injector(encoder, ps3.inject_layers) if ps3.inject_layers else None
            self._ps3_gen = torch.Generator().manual_seed(int(torch.initial_seed()) % (2**31))
        self._ps3_sel_loss = None
        self._ps3_metrics = None
        self._ps3_last_origins = None
        # PS3 crops IN the LLM sequence (`--vision_3d_ps3_inline`, enable_ps3_inline): off -> nothing here exists
        self.ps3_inline = False
        self.ps3_inline_layout = None      # (K, t, h, w): K crops of a t*h*w merged-token lattice each
        self.ps3_inline_pos = None         # Linear(Fourier(z,y,x) -> llm_hidden), zero-init
        self.ps3_inline_n_freq = 0
        # 05-Nov fixes (all off -> None, nothing built, forward unchanged):
        self.embed_norm_fast = None        # EmbedRMSNorm on the fast <video> embeddings (enable_embed_norm)
        self.embed_norm_crop = None        # ... on the inline crop content embeddings
        self.embed_norm_pos = None         # ... on the inline crop position embeddings ('scaled' position mode)
        self.proj_crop = None              # dedicated crop projector (enable_ps3_crop_proj)
        self.ps3_inline_pos_mode = 'zero'
        # 06-Nov: 'slot' = inline crop tokens get fixed M-RoPE slots after the fast grid (original); 'spatial' = the
        # template re-positions them at their true location in the fast grid's frame (ground_attn.spatial_crop_positions)
        self.ps3_inline_rope = 'slot'
        # 06-Nov two-pass zoom (inference only): per volume of the NEXT forward, (n, 3) normalised (z, y, x) centres
        # the first n crops are placed on (e.g. pass-1 box centres); the rest are the selector's peaks. The caller
        # sets it before generate() and resets it to None afterwards (every visual forward meanwhile uses it).
        self._ps3_forced_centers = None

    def enable_embed_norm(self, rms: float):
        """Scale fix: fast (and inline crop) embeddings are RMS-normalised to `rms` (learned per-channel gain).
        Call after enable_ps3_inline so the crop norm is built too. New params: embed_norm_fast/_crop.*"""
        from .slowfast import EmbedRMSNorm
        if not self.slowfast:
            raise ValueError('--vision_3d_embed_norm requires --vision_3d_slowfast.')
        self.embed_norm_fast = EmbedRMSNorm(self.llm_hidden_size, rms)
        if self.ps3_inline:
            self.embed_norm_crop = EmbedRMSNorm(self.llm_hidden_size, rms)

    def enable_ps3_crop_proj(self):
        """Dedicated crop projector for the inline crops (replaces proj_fast([t, t])). Built here (before the
        weight overlay, so a trained one reloads); `init_from(proj_fast)` runs after the overlay when the
        checkpoint had none. New params/buffers: proj_crop.*"""
        from .slowfast import CropProjector
        if not self.ps3_inline:
            raise ValueError('--vision_3d_ps3_crop_proj requires --vision_3d_ps3_inline.')
        self.proj_crop = CropProjector(self.encoder_dim, self.llm_hidden_size)

    def enable_ps3_inline_pos_scaled(self, rms: float, frac: float = 0.5):
        """'scaled' crop positions: ps3_inline_pos gets a default (non-zero) init and its output is RMS-normalised
        with a gain at `frac` x the content scale, so the position is visible from step 0 and bounded."""
        from .slowfast import EmbedRMSNorm
        if not self.ps3_inline or self.embed_norm_fast is None:
            raise ValueError("--vision_3d_ps3_inline_pos scaled requires --vision_3d_ps3_inline and --vision_3d_embed_norm.")
        self.ps3_inline_pos.reset_parameters()
        self.embed_norm_pos = EmbedRMSNorm(self.llm_hidden_size, float(rms) * float(frac))
        self.ps3_inline_pos_mode = 'scaled'

    def enable_ps3_inline(self, n_freq: int = 8):
        """Option D: also splice each volume's K PS3 crop encodings into the LLM SEQUENCE, right after its fast
        tokens (they stay in the cross-attn K/V too). A crop token is projected by the trained fast projector (a
        single token's avg == max, so it lands in the fast tokens' input space) plus a zero-initialised projection
        of its exact volume position (z, y, x Fourier features), since its rotary position is a fixed per-crop
        lattice slot (crops are chosen inside the forward, after position ids are built). New params:
        ps3_inline_pos.* only; identity to the cross-attn/box-head paths."""
        from .slowfast import coord_feature_dim
        if self.ps3 is None:
            raise ValueError('--vision_3d_ps3_inline requires --vision_3d_ps3.')
        ad = self.adapter
        tps, ps, m = ad.temporal_patch_size, ad.patch_size, ad.merge_size
        d, h, w = self.ps3.out_dhw
        lay = (int(self.ps3.k), d // tps, h // (ps * m), w // (ps * m))
        if lay[1] * lay[2] * lay[3] != self.ps3.crop_tokens(ps, tps, m):
            raise ValueError(f'vision_3d ps3 inline: crop lattice {lay[1:]} != crop_tokens '
                             f'{self.ps3.crop_tokens(ps, tps, m)}')
        self.ps3_inline = True
        self.ps3_inline_layout = lay
        self.ps3_inline_n_freq = int(n_freq)
        self.ps3_inline_pos = nn.Linear(coord_feature_dim(self.ps3_inline_n_freq), self.llm_hidden_size)
        nn.init.zeros_(self.ps3_inline_pos.weight)
        nn.init.zeros_(self.ps3_inline_pos.bias)

    @property
    def ps3_inline_tokens(self) -> int:
        """Extra <video> tokens per volume from inline crops (0 when off)."""
        if not self.ps3_inline:
            return 0
        k, t, h, w = self.ps3_inline_layout
        return k * t * h * w

    def _ps3_inline_embeds(self, crops, coords):
        """Per volume: (K*crop_tokens, enc_dim) crop tokens + their (z,y,x) -> (K*crop_tokens, llm_hidden)."""
        from .slowfast import coord_features, fast_out_dim
        out = []
        dup = fast_out_dim(self.encoder_dim, self.fast_pool) == 2 * self.encoder_dim
        pdt = self.ps3_inline_pos.weight.dtype
        for c, xyz in zip(crops, coords):
            x = c.to(self.dtype)
            if self.proj_crop is not None:                     # dedicated crop projector (centred, LayerNorm)
                content = self.proj_crop(x)
            else:
                if dup:                                        # avg+max pool of one token == [token, token]
                    x = torch.cat([x, x], dim=-1)
                content = self.proj_fast(x)
            if self.embed_norm_crop is not None:               # scale fix: text-embedding scale
                content = self.embed_norm_crop(content)
            pos = self.ps3_inline_pos(coord_features(xyz.to(c.device).float(), self.ps3_inline_n_freq).to(pdt))
            if self.embed_norm_pos is not None:                # 'scaled' positions: bounded, visible from step 0
                pos = self.embed_norm_pos(pos)
            out.append(content + pos.to(content.dtype))
        return out

    @property
    def dtype(self) -> torch.dtype:
        return self.proj[0].weight.dtype

    def _to_tokens(self, feats: torch.Tensor) -> torch.Tensor:
        """Coerce an encoder output into a (tokens, encoder_dim) sequence."""
        if feats.dim() == 5:  # (B, C, D, H, W) feature map -> (B*D*H*W, C)
            feats = feats.permute(0, 2, 3, 4, 1).reshape(-1, feats.shape[1])
        elif feats.dim() == 3:  # (B, N, C) -> (B*N, C)
            feats = feats.reshape(-1, feats.shape[-1])
        elif feats.dim() != 2:  # 2 -> already (N, C)
            raise ValueError(f'vision_3d: unexpected encoder output rank {feats.dim()} (shape {tuple(feats.shape)}).')
        return feats

    def _encode_one(self, volume: torch.Tensor) -> torch.Tensor:
        """Run the encoder on a single (T, C, H, W) volume -> (M, encoder_dim) tokens (generic path)."""
        x = volume.permute(1, 0, 2, 3).unsqueeze(0)  # (1, C, D, H, W)
        feats = self.encoder(x.to(next(self.encoder.parameters()).dtype))
        if hasattr(feats, 'last_hidden_state'):
            feats = feats.last_hidden_state
        return self._to_tokens(feats)

    def forward(self, pixel_values_volumes: torch.Tensor, grid=None, ps3_inputs=None) -> torch.Tensor:
        """Map a batch of volumes (n_vol, T, C, H, W) to (n_vol * max_tokens, llm_hidden_size).
        ps3_inputs (PS3 only): {'native': [int16 (D,H,W)], 'stats': [(C,2) | None], 'boxes': [(n,6)]} per volume."""
        if self.max_tokens is None:
            raise ValueError('Vision3DBackbone requires max_tokens (== vision_3d_max_tokens) to be set for volumes.')
        vols = pixel_values_volumes
        if torch.is_tensor(vols) and vols.dim() == 4:  # single volume tensor -> add volume-batch axis
            vols = vols.unsqueeze(0)
        # (variable mode passes a LIST of (T,C,H,W) tensors with differing sizes -> iterate as-is)

        if self.slowfast:
            return self._slowfast_forward(vols, grid, ps3_inputs)

        if self.variable_tokens:
            # Variable-length: each volume keeps its native (variable) token count. No pooling, no
            # resampler -- just project each encoder token into LLM space and concat across volumes.
            if self.resampler is not None:
                raise ValueError('Vision3DBackbone: variable_tokens is incompatible with a resampler '
                                 '(a resampler emits a fixed number of tokens).')
            if self.adapter is not None:
                feats = self.adapter(self.encoder, vols, self.max_tokens, grid, variable=True)  # (sum M_i, enc_dim)
            else:
                feats = torch.cat([self._encode_one(v) for v in vols], dim=0)
            # Stash pre-projector per-volume tokens for the aux ML-Decoder head (training only). Split the
            # concatenated (sum M_i, enc_dim) by each volume's merged token count (derived from its shape
            # via the adapter's patch geometry -- matches the adapter's own per-volume split).
            if self.aux_head is not None and self.training and self.adapter is not None:
                ad = self.adapter
                counts = [(v.shape[0] // ad.temporal_patch_size) * (v.shape[2] // ad.patch_size)
                          * (v.shape[3] // ad.patch_size) // (ad.merge_size ** 2) for v in vols]
                self._aux_feats = list(torch.split(feats, counts, dim=0))
            else:
                self._aux_feats = None
            if self.training:
                self._rankreg_feats = feats             # pre-proj tokens for the VICReg rank-reg loss
            return self.proj(feats.to(self.dtype))  # (sum M_i, llm_hidden_size)

        if self.resampler is not None:
            # Learned path: get the encoder's FULL (unpooled) tokens per volume, then let the resampler
            # cross-attend max_tokens latent queries over them and map to llm_hidden_size (no mean-pool, no proj).
            if self.adapter is not None:
                feats = self.adapter(self.encoder, vols, self.max_tokens, grid, pool=False)  # (n_vol, M, enc_dim)
            else:
                feats = torch.stack([self._encode_one(v) for v in vols], dim=0)  # (n_vol, M, enc_dim)
            latents = self.resampler(feats)  # (n_vol, max_tokens, llm_hidden_size)
            return latents.reshape(-1, latents.shape[-1])  # (n_vol * max_tokens, llm_hidden_size)

        if self.adapter is not None:
            # adapter handles the encoder's native input/forward and returns (n_vol * max_tokens, encoder_dim)
            feats = self.adapter(self.encoder, vols, self.max_tokens, grid)
        else:
            feats = torch.cat([pool_tokens_to(self._encode_one(v), self.max_tokens) for v in vols], dim=0)
        return self.proj(feats.to(self.dtype))

    def _slowfast_forward(self, vols, grid, ps3_inputs=None) -> torch.Tensor:
        """Slow-Fast path. Produce FAST tokens (3D avg+max pool of each volume's merged tokens -> proj_fast,
        a fixed `fast_count` per volume, spliced into <video>) and stash the full per-volume SLOW tokens for
        the LLM cross-attention (consumed in a later step). Qwen-VL adapter only (needs its patch geometry).
        PS3 on: K high-res crop encodings per volume are appended to its slow tokens (`_ps3_forward`)."""
        from .slowfast import fast_pool_3d
        ad = self.adapter
        if ad is None or not all(hasattr(ad, a) for a in ('temporal_patch_size', 'patch_size', 'merge_size')):
            raise ValueError('vision_3d slowfast requires a Qwen-VL adapter (patch geometry); got '
                             f'{type(ad).__name__ if ad else None}.')
        tps, ps, m = ad.temporal_patch_size, ad.patch_size, ad.merge_size
        # full (unpooled) merged tokens per volume, concatenated in volume order, then split per volume.
        cap = None
        if self.ps3 is not None and self.ps3_injector is not None:
            from .ps3 import PS3Context
            cap = PS3Context(self.ps3.inject_layers, merge_size=m)     # low-res hidden states for injection
            feats = ad(self.encoder, vols, self.max_tokens, grid, variable=True, encoder_kwargs={'ps3_capture': cap})
        else:
            feats = ad(self.encoder, vols, self.max_tokens, grid, variable=True)  # (sum_i M_i, enc_dim)
        merged, grids = [], []
        for v in vols:
            gt, gh, gw = v.shape[0] // tps, v.shape[2] // ps, v.shape[3] // ps
            gh_m, gw_m = gh // m, gw // m
            merged.append(gt * gh_m * gw_m)
            grids.append((gt, gh_m, gw_m))              # gt-major merged grid (matches qwen_vl merger layout)
        if sum(merged) != feats.shape[0]:
            raise ValueError(f'vision_3d slowfast: merged token counts {sum(merged)} != adapter output '
                             f'{feats.shape[0]} (grid/merge mismatch).')
        per_vol = list(torch.split(feats, merged, dim=0))
        # 26-Nov slow_source 'stage1': the slow K/V come from the two-stage merger's FIRST stage of this (low-res)
        # forward -- slow_r x the in-plane resolution of the merged grid the fast tokens pool. Read BEFORE
        # _ps3_forward (its crop forward overwrites the stash). 'merged' = old behaviour (slow = per_vol).
        slow_src, slow_grids = per_vol, grids
        if self.slow_source == 'stage1':
            from .geometry import stage1_to_grid
            r = int(self.slow_r)
            s1 = getattr(getattr(self.encoder, 'merger', None), '_last_stage1', None)
            if s1 is None or s1.shape[0] != feats.shape[0] * r * r:
                raise ValueError(f'vision_3d slow_source=stage1: merger stage-1 stash '
                                 f'{None if s1 is None else tuple(s1.shape)} != {feats.shape[0]} merged x {r * r}.')
            parts = torch.split(s1, [n * r * r for n in merged], dim=0)
            slow_src = [stage1_to_grid(t, g, r) for t, g in zip(parts, grids)]
            slow_grids = [(g[0], g[1] * r, g[2] * r) for g in grids]
            self.encoder.merger._last_stage1 = None
        fast_out, slow_out = [], []
        for tok, g, stok in zip(per_vol, grids, slow_src):
            fast = fast_pool_3d(tok, g, self.fast_grid, self.fast_pool)          # (fast_count, C or 2C)
            fast_out.append(self.proj_fast(fast.to(self.dtype)))                  # (fast_count, llm_hidden)
            slow_out.append(stok)                                                # full tokens (cap at conditioning)
        self._rankreg_feats = torch.cat(per_vol, dim=0) if self.training else None   # PRE-proj (merged) tokens
        # B2 / box head: normalised (z, y, x) (+ half-extent) per slow token, same order as slow_out (only when
        # the cross-attn position tags or the box head use them)
        want_coords = int(getattr(self, 'crossattn_pos_n_freq', 0) or 0) > 0 or self.box_head is not None
        coords = [grid_token_coords(g, device=t.device) for t, g in zip(slow_out, slow_grids)] if want_coords \
            else None
        half = [grid_token_half(g, t.shape[0], device=t.device) for t, g in zip(slow_out, slow_grids)] \
            if want_coords else None
        inline = None
        if self.ps3 is not None:
            crops = self._ps3_forward(per_vol, grids, vols, ps3_inputs or {}, cap)
            if self.ps3_inline:
                inline = self._ps3_inline_embeds(crops, self._ps3_crop_coords)
            slow_out = [torch.cat([s, c.to(s.dtype)], dim=0) for s, c in zip(slow_out, crops)]
            if want_coords:
                coords = [torch.cat([c, cc.to(c.device)], dim=0) for c, cc in zip(coords, self._ps3_crop_coords)]
                half = [torch.cat([h, ch.to(h.device)], dim=0) for h, ch in zip(half, self._ps3_crop_half)]
        # Stash slow tokens (pre-proj, enc_dim) for the cross-attention conditioning step; kept in-graph.
        self._slow_tokens = slow_out
        self._slow_coords = coords
        self._slow_half = half
        fast = torch.cat(fast_out, dim=0)               # (n_vol * fast_count, llm_hidden)
        # POST-proj FAST tokens, for the fast-channel anti-collapse rank-reg (the fast <video> tokens were
        # observed to collapse to rank ~1 while the pre-proj encoder stayed high-rank; see TRAINING/SLOWFAST md).
        # Taken BEFORE the embed-norm scale fix: the VICReg variance hinge (std >= gamma) would otherwise push the
        # norm gain back up to the old, too-large scale.
        self._rankreg_fast_feats = fast if self.training else None
        if self.embed_norm_fast is not None:            # scale fix: fast tokens at text-embedding scale
            fast_out = [self.embed_norm_fast(f) for f in fast_out]
            fast = torch.cat(fast_out, dim=0)
        if inline is not None:                          # per volume: [fast tokens, inline crop tokens]
            return torch.cat([t for f, c in zip(fast_out, inline) for t in (f, c)], dim=0)
        return fast

    def _ps3_forward(self, per_vol, grids, vols, ps3_inputs, cap):
        """PS3: select K regions per volume on the low-res tokens, encode native high-res crops of them through
        the same encoder in the global frame (optionally with low-res KV injection) and return each volume's
        merged crop tokens (K * crop_tokens, enc_dim). Stashes the selection loss + metrics on the backbone."""
        import math
        from swift.utils.ct_boxes import boxes_to_token_mask
        from . import ps3 as P
        cfg, ad = self.ps3, self.adapter
        tps, ps, m = ad.temporal_patch_size, ad.patch_size, ad.merge_size
        n = len(per_vol)

        def _get(key):
            v = list(ps3_inputs.get(key) or [])
            return (v + [None] * n)[:n]

        natives, stats, boxes = _get('native'), _get('stats'), _get('boxes')
        dev = per_vol[0].device
        crop_dhw, out_dhw, align = tuple(cfg.crop), cfg.out_dhw, cfg.align(ps, tps, m)
        head_dtype = next(self.ps3_sel_head.parameters()).dtype
        side = int(getattr(self.encoder, 'num_grid_per_side', 48))
        crops, origins_all, pos, idx, wts, cgrids, crop_coords, crop_half = [], [], [], [], [], [], [], []
        crop_vol, crop_slabs, lowres_scale = [], [], []
        losses, recalls, n_gt = [], [], 0
        forced_inf = None if self.training else self._ps3_forced_centers            # caller sets AND clears it
        for i, (tok, g) in enumerate(zip(per_vol, grids)):
            logits = self.ps3_sel_head(tok.to(head_dtype)).float()                    # (M,)
            b = boxes[i]
            b = b.detach().float().cpu() if (b is not None and b.numel()) else None
            if b is not None:
                tgt = boxes_to_token_mask(b, g, dilate=cfg.mask_dilate).flatten().to(dev)
                losses.append(P.sigmoid_focal_loss(logits, tgt, cfg.focal_alpha, cfg.focal_gamma))
                n_gt += b.shape[0]
            else:
                losses.append(logits.sum() * 0.0)                                    # keep the head in the graph
            native, st = natives[i], stats[i]
            if native is None:                                                       # dummy / no native volume
                native, st = torch.full(crop_dhw, P.AIR_HU, dtype=torch.int16, device=dev), None
            native = native.to(dev)
            dhw = tuple(int(x) for x in native.shape)
            scores = torch.sigmoid(logits.detach()).view(*g)
            nms = tuple(max(1, int(math.ceil(crop_dhw[a] / dhw[a] * g[a] / 2))) for a in range(3))
            pred = P.propose_centers(scores, cfg.k, nms)                             # predicted-only, deterministic
            if b is not None:
                pw = P.window_box_norm(P.crop_origins(P.tokens_to_norm(pred, g), dhw, crop_dhw, align), crop_dhw, dhw)
                recalls.append(P.selection_recall(b, pw))
            centers = P.tokens_to_norm(pred, g)
            if self.training:
                forced_tok, forced_norm = None, None
                if b is not None:
                    n_f = min(b.shape[0], max(1, int(cfg.k * cfg.gt_frac)))
                    sel = b[torch.randperm(b.shape[0], generator=self._ps3_gen)[:n_f]]
                    c = torch.stack([(sel[:, 0] + sel[:, 1]) / 2, (sel[:, 3] + sel[:, 5]) / 2,
                                     (sel[:, 2] + sel[:, 4]) / 2], 1)               # (z, y, x) box centres
                    span = torch.tensor([crop_dhw[a] / dhw[a] for a in range(3)])
                    c = (c + (torch.rand(c.shape, generator=self._ps3_gen) * 2 - 1) * cfg.jitter * span).clamp(0, 1)
                    t = torch.minimum((c * torch.tensor(g, dtype=torch.float)).long(), torch.tensor(g) - 1)
                    keep, seen = [], set()
                    for j, row in enumerate(t.tolist()):                              # one GT crop per token
                        if tuple(row) not in seen:
                            seen.add(tuple(row))
                            keep.append(j)
                    forced_tok, forced_norm = t[keep], c[keep]
                ct = P.propose_centers(scores, cfg.k, nms, forced=forced_tok, n_random=max(1, cfg.k // 4),
                                       generator=self._ps3_gen)
                centers = P.tokens_to_norm(ct, g)
                if forced_norm is not None:
                    centers[:forced_norm.shape[0]] = forced_norm                      # exact (sub-token) centres
            elif forced_inf is not None and i < len(forced_inf) and forced_inf[i] is not None \
                    and len(forced_inf[i]):
                # two-pass zoom: crops on the given centres first (deduplicated per token), then selector peaks
                f_tok, f_norm = P.forced_token_centers(torch.as_tensor(forced_inf[i], dtype=torch.float).cpu(), g,
                                                       cfg.k)
                ct = P.propose_centers(scores, cfg.k, nms, forced=f_tok)
                centers = P.tokens_to_norm(ct, g)
                centers[:f_norm.shape[0]] = f_norm
            origins = P.crop_origins(centers, dhw, crop_dhw, align)
            origins_all.append(origins)
            crop_coords.append(crop_token_coords(origins, crop_dhw, dhw, cfg.zoom, ps, tps, m, device=dev))
            crop_half.append(crop_token_half(crop_coords[-1].shape[0], dhw, cfg.zoom, ps, tps, m, device=dev))
            crops.append(P.extract_crops(native, origins, crop_dhw, out_dhw, self.ps3_windows,
                                         st.to(dev) if st is not None else None))
            p_, i_, w_, g_ = P.crop_vision_inputs(origins, crop_dhw, dhw, cfg.zoom, ps, tps, m, side)
            pos.append(p_)
            idx.append(i_)
            wts.append(w_)
            cgrids.append(g_)
            for z0 in origins[:, 0].tolist():
                crop_vol.append(i)
                crop_slabs.append([min(g[0] - 1, int((z0 + (s + 0.5) * tps) / dhw[0] * g[0]))
                                   for s in range(crop_dhw[0] // tps)])
            lowres_scale.append((cfg.zoom * dhw[1] / vols[i].shape[2], cfg.zoom * dhw[2] / vols[i].shape[3]))

        crop_vols = [c for cs in crops for c in cs]                                   # n*K (T, C, h, w)
        ek = {'position_ids': torch.cat(pos).to(dev), 'bilinear_indices': torch.cat(idx, 1).to(dev),
              'bilinear_weights': torch.cat(wts, 1).to(dev)}
        if cap is not None:
            lowres_grids = torch.tensor([[v.shape[0] // tps, v.shape[2] // ps, v.shape[3] // ps] for v in vols])
            ek['ps3_inject'] = self.ps3_injector.build_context(cap, lowres_grids, torch.cat(cgrids), crop_vol,
                                                               crop_slabs, lowres_scale)
        feats = ad(self.encoder, crop_vols, self.max_tokens, None, variable=True, encoder_kwargs=ek)
        per = cfg.k * cfg.crop_tokens(ps, tps, m)
        self._ps3_sel_loss = torch.stack(losses).mean()
        recalls = [r for r in recalls if r is not None]
        self._ps3_metrics = {'sel_recall': (sum(recalls) / len(recalls)) if recalls else None, 'n_gt_boxes': n_gt}
        self._ps3_last_origins = origins_all
        self._ps3_crop_coords = crop_coords                                       # per volume (K*crop_tokens, 3)
        self._ps3_crop_half = crop_half
        return list(torch.split(feats, [per] * n, dim=0))

    # ---------------------------------------------------------------- box head (`--vision_3d_box_head`) ----
    def _box_head_runs(self, exclude_samples=()):
        """Yield (b, positions, tgt_boxes, centre, size, attn, coords, half) per sample with box queries, from the
        stashed queries (template), captured final hidden state (hook) and padded slow tokens/coords/half."""
        from .box_head import final_hidden
        q, kv = getattr(self, '_box_queries', None), getattr(self, '_slow_kv_padded', None)
        h = final_hidden(self) if q else None
        mask, coords, half = (getattr(self, '_slow_mask_padded', None), getattr(self, '_slow_coords_padded', None),
                              getattr(self, '_slow_half_padded', None))
        if not q or h is None or kv is None or mask is None or coords is None or half is None:
            return
        by_b = {}
        for item in q:   # (b, pos, box) or (b, pos, box, group) -- group = "<turn>:<label>" (Hungarian matching)
            b, pos, box = item[:3]
            if b not in exclude_samples and b < h.shape[0] and pos < h.shape[1]:
                by_b.setdefault(b, []).append((pos, box, item[3] if len(item) > 3 else ''))
        for b, items in sorted(by_b.items()):
            valid = mask[b].bool()
            if not valid.any():
                continue
            pos = torch.tensor([p for p, _, _ in items], device=h.device)
            tgt = torch.tensor([bx for _, bx, _ in items], device=h.device, dtype=torch.float32)
            self._box_groups = [g for _, _, g in items]
            c = coords[b][valid].to(h.device)
            hf = half[b][valid].to(h.device)
            centre, size, attn = self.box_head(h[b, pos], kv[b][valid], c)
            yield b, pos, tgt, centre, size, attn, c, hf

    def _box_head_clear(self):
        self._box_queries = None
        self._box_hidden = None
        self._box_capture_armed = False

    def box_head_loss(self, attn_lambda: float = 1.0, exclude_samples=(), match: str = 'order'):
        """Mean box-head loss over this forward's queries + metrics. Always returns a tensor connected to every
        head parameter (0 when there are no queries) so distributed ranks keep identical parameter usage.
        match='order': query k is trained on the k-th GT box of the answer; 'hungarian': targets are re-assigned
        among same-label boxes of the same answer by minimum-cost matching (order-free set loss)."""
        from .box_head import box_head_loss_terms, hungarian_targets
        if self.box_head is None:
            return None, {}
        terms, ious, attn_in, cerr, per_sample = [], [], [], [], {}
        for b, _pos, tgt, centre, size, attn, c, hf in self._box_head_runs(exclude_samples):
            if match == 'hungarian':
                tgt = hungarian_targets(centre, size, tgt, self._box_groups)
            elif match == 'hungarian_any':      # 06-Nov: order-free over ALL boxes of an answer (label ignored) --
                # shuffled lists whose label comes AFTER the box (e.g. anatomy): at the '[' query the model has not
                # said which structure it is writing, so a same-label (= unique) match would be a random target
                tgt = hungarian_targets(centre, size, tgt, [g.split(':', 1)[0] for g in self._box_groups])
            loss, m = box_head_loss_terms(centre, size, attn, tgt, c, hf, attn_lambda)
            import os as _os
            if _os.environ.get('CT_GRAD_DIAG'):    # diagnostic only (trainer _grad_diag): predicted vs target boxes
                from .box_head import center_size_to_box
                self._diag_bh = (getattr(self, '_diag_bh', None) or []) + [
                    (b, center_size_to_box(centre.detach(), size.detach()).float().cpu(), tgt.detach().float().cpu())]
            terms.append(loss)
            ious.append(m['iou'])
            attn_in.append(m['attn_in'])
            cerr.append(m['centre_err'])
            per_sample[b] = {'iou': m['iou'], 'attn_in': m['attn_in']}     # per-query, for per-channel logging
        self._box_head_clear()
        zero = sum(p.sum() for p in self.box_head.parameters()) * 0.0
        if not terms:
            return zero.float(), {}
        loss = torch.cat(terms).mean() + zero.float()
        return loss, {'iou': torch.cat(ious).mean(), 'attn_in': torch.cat(attn_in).mean(),
                      'centre_err': torch.cat(cerr).mean(), 'n': sum(t.numel() for t in terms),
                      'per_sample': per_sample}

    @torch.no_grad()
    def box_head_predict(self):
        """Predicted boxes [[z0,z1,x0,y0,x1,y1] in 0-1] for this forward's queries, in query order."""
        from .box_head import center_size_to_box
        out = []
        for _b, pos, _tgt, centre, size, _attn, _c, _h in self._box_head_runs():
            order = torch.argsort(pos)
            out += center_size_to_box(centre[order], size[order]).tolist()
        self._box_head_clear()
        return out

    def num_fast_tokens(self) -> int:
        """Fixed fast-token count per volume when slow-fast is on (== Tf*Hf*Wf)."""
        return int(self.fast_grid[0] * self.fast_grid[1] * self.fast_grid[2])

    def num_tokens(self, grid=None) -> Optional[int]:
        """Tokens emitted per volume (== the pooling budget; fast_count when slow-fast is on)."""
        if self.slowfast:
            return self.num_fast_tokens() + self.ps3_inline_tokens
        return self.max_tokens
