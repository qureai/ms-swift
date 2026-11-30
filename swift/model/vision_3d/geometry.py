# Copyright (c) ModelScope Contributors. All rights reserved.
"""Re-patch the 3D encoder (19-Nov): patch size / temporal patch (conv depth) / spatial merge different from the
source tower's own geometry, while keeping every pretrained AND already-trained weight.

Example (16-Nov 10k config): Qwen3.5 tower 16 / 2 / 2 -> 8 / 4 / 4.
  * patch 16 -> 8: the ViT works on 8x8 px patches (4x the patches per slice) -> finer in-plane features.
  * temporal patch 2 -> 4: the 3D conv integrates 4 slices per patch -> half the patches along z.
  * merge 2x2 -> 4x4: one merged (LLM / cross-attn) token still covers 32x32 px, so the slow token grid, the fast
    grid, PS3 crop tokens and every downstream module keep their shapes.

Weight transfer (`resample_patch_kernel`): the new kernel is chosen so that, at step 0, the new conv applied to the
volume gives EXACTLY the old conv's response on the volume zoomed `ps_old/ps_new`x in-plane (nearest) and averaged
over groups of `tps_new/tps_old` slices. The ViT therefore starts on inputs it has already been trained on (the
same anatomy shown ~2x larger), not on random features.

Merger (`TwoStageMerger`): merge m = r * m0. Stage 1 is the ORIGINAL (pretrained / trained) m0 x m0 merger applied
to each m0 x m0 sub-block of an m x m block; stage 2 is a new Linear(r*r*out -> out) initialised to the AVERAGE of
the r*r sub-block tokens. Patch order inside an m x m block is row-major (Qwen's layout for merge m), so stage 1
regroups it into sub-blocks before calling the old merger.

Checkpoint conversion (`adapt_state_to_geometry`): an old checkpoint's `encoder.patch_embed.proj.weight` is resampled
to the new kernel and `encoder.merger.*` is renamed to `encoder.merger.stage1.*`, so warm-starting a 16/2/2 checkpoint
into an 8/4/4 model loads every tensor. A checkpoint SAVED with the new geometry has matching shapes (no conversion).
"""
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from swift.utils import get_logger

logger = get_logger()


def resample_patch_kernel(w: torch.Tensor, tps_new: int, ps_new: int) -> torch.Tensor:
    """(out, C, tps_old, ps_old, ps_old) -> (out, C, tps_new, ps_new, ps_new).

    In-plane smaller patch (ps_old = f * ps_new): each new tap = SUM of an f x f block of old taps (old conv on an
    f x nearest-upsampled image). In-plane larger patch: old taps repeated f x f and divided by f^2.
    Deeper conv (tps_new = g * tps_old): each old slice tap is spread over g new slices and divided by g (old conv
    on the mean of every g slices). Shallower conv: g old slice taps summed."""
    out, c, t0, p0, p0b = w.shape
    assert p0 == p0b, f'non-square patch kernel {tuple(w.shape)}'
    wf = w.float()
    if ps_new < p0:
        if p0 % ps_new:
            raise ValueError(f'vision_3d geometry: patch {p0} -> {ps_new} needs an integer ratio')
        f = p0 // ps_new
        wf = wf.reshape(out, c, t0, ps_new, f, ps_new, f).sum(dim=(4, 6))
    elif ps_new > p0:
        if ps_new % p0:
            raise ValueError(f'vision_3d geometry: patch {p0} -> {ps_new} needs an integer ratio')
        f = ps_new // p0
        wf = wf.repeat_interleave(f, dim=3).repeat_interleave(f, dim=4) / (f * f)
    if tps_new > t0:
        if tps_new % t0:
            raise ValueError(f'vision_3d geometry: temporal patch {t0} -> {tps_new} needs an integer ratio')
        g = tps_new // t0
        wf = wf.repeat_interleave(g, dim=2) / g
    elif tps_new < t0:
        if t0 % tps_new:
            raise ValueError(f'vision_3d geometry: temporal patch {t0} -> {tps_new} needs an integer ratio')
        g = t0 // tps_new
        wf = wf.reshape(out, c, tps_new, g, ps_new, ps_new).sum(dim=3)
    return wf.to(w.dtype)


class TwoStageMerger(nn.Module):
    """m x m merge = the original m0 x m0 merger on each sub-block (stage1) + an averaging-initialised Linear over the
    r*r sub-block tokens (stage2), r = m // m0. Input: (N, D) patch features in Qwen's merge-m order."""

    def __init__(self, stage1: nn.Module, m0: int, r: int, hidden_size: int, out_dim: int):
        super().__init__()
        self.stage1 = stage1
        self.m0, self.r = int(m0), int(r)
        self.hidden_size = int(hidden_size)          # per-patch width D
        self.out_dim = int(out_dim)
        p = next(stage1.parameters())
        self.stage2 = nn.Linear(self.r * self.r * self.out_dim, self.out_dim, bias=True).to(device=p.device,
                                                                                          dtype=p.dtype)
        with torch.no_grad():
            eye = torch.eye(self.out_dim, dtype=torch.float32, device=p.device) / (self.r * self.r)
            self.stage2.weight.copy_(eye.repeat(1, self.r * self.r).to(p.dtype))
            self.stage2.bias.zero_()
        # 26-Nov `--vision_3d_slow_source stage1`: keep the stage-1 tokens of the last forward (in-graph) so the
        # slow-fast backbone can use them as the cross-attn K/V at r x the in-plane resolution. Off by default.
        self.keep_stage1 = False
        self._last_stage1 = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m0, r, d = self.m0, self.r, x.shape[-1]
        # (blocks, m, m, D) row-major -> sub-blocks (blocks, r, r, m0, m0, D): rows (ri, a), cols (rj, b)
        x = x.reshape(-1, r, m0, r, m0, d).permute(0, 1, 3, 2, 4, 5).reshape(-1, d)
        y = self.stage1(x)                                          # (blocks * r*r, out) -- each m0 x m0 sub-block
        self._last_stage1 = y if self.keep_stage1 else None         # (blocks * r*r, out), order (block, ri, rj)
        return self.stage2(y.reshape(-1, r * r * y.shape[-1]))      # (blocks, out)


def stage1_to_grid(stage1: torch.Tensor, grid, r: int) -> torch.Tensor:
    """One volume's stage-1 tokens (blocks * r*r, D) in TwoStageMerger order (block = merged token in gt-major
    (gt, gh_m, gw_m) order, then sub-block (ri, rj)) -> (gt * gh_m*r * gw_m*r, D) in gt-major row-major order of
    the FINER (gt, gh_m*r, gw_m*r) grid (the same layout as the merged grid, r x denser in-plane)."""
    gt, gh_m, gw_m = (int(x) for x in grid)
    d = stage1.shape[-1]
    return (stage1.reshape(gt, gh_m, gw_m, r, r, d).permute(0, 1, 3, 2, 4, 5)
            .reshape(gt * gh_m * r * gw_m * r, d))


def tower_geometry(tower: nn.Module) -> Tuple[int, int, int]:
    cfg = tower.config
    return int(cfg.patch_size), int(cfg.temporal_patch_size), int(cfg.spatial_merge_size)


def apply_encoder_geometry(tower: nn.Module, patch_size: Optional[int], temporal_patch_size: Optional[int],
                           merge_size: Optional[int]) -> bool:
    """In-place: re-patch a Qwen-VL tower (patch_embed conv + config + merger). None = keep that dimension.
    Must run AFTER the CT-channel patch-embed reinit (ensure_conv3d_patch_embed) and BEFORE the adapter / STA /
    weight overlay. Returns True if anything changed."""
    ps0, tps0, m0 = tower_geometry(tower)
    ps, tps, m = int(patch_size or ps0), int(temporal_patch_size or tps0), int(merge_size or m0)
    if (ps, tps, m) == (ps0, tps0, m0):
        return False
    if m % m0:
        raise ValueError(f'vision_3d geometry: merge {m} must be a multiple of the source merge {m0}')
    pe = tower.patch_embed
    conv = pe.proj
    new = nn.Conv3d(conv.in_channels, conv.out_channels, kernel_size=(tps, ps, ps), stride=(tps, ps, ps),
                    bias=conv.bias is not None).to(device=conv.weight.device, dtype=conv.weight.dtype)
    with torch.no_grad():
        new.weight.copy_(resample_patch_kernel(conv.weight.data, tps, ps))
        if conv.bias is not None:
            new.bias.copy_(conv.bias.data)
    pe.proj = new
    pe.patch_size, pe.temporal_patch_size = ps, tps
    cfg = tower.config
    cfg.patch_size, cfg.temporal_patch_size, cfg.spatial_merge_size = ps, tps, m
    tower.patch_size = ps
    tower.spatial_merge_size = m
    tower.spatial_merge_unit = m * m
    if m != m0:
        hidden = int(cfg.hidden_size)
        out_dim = int(getattr(cfg, 'out_hidden_size', None) or hidden)
        tower.merger = TwoStageMerger(tower.merger, m0, m // m0, hidden, out_dim)
    logger.info(f'vision_3d: encoder RE-PATCHED {ps0}/{tps0}/{m0} -> {ps}/{tps}/{m} (patch / temporal patch / merge): '
                f'patch kernel resampled {tuple(conv.weight.shape)} -> {tuple(new.weight.shape)}'
                + (f', two-stage merger ({m0}x{m0} pretrained + new {m // m0}x{m // m0} averaging stage)'
                   if m != m0 else '') + '.')
    return True


def adapt_state_to_geometry(backbone: nn.Module, state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Convert an overlay state dict (keys relative to `visual_3d.`) saved with a different encoder geometry:
    resample the patch kernel, and rename a flat merger to the two-stage merger's stage1."""
    enc = getattr(backbone, 'encoder', None)
    if enc is None or not hasattr(enc, 'patch_embed'):
        return state
    key = 'encoder.patch_embed.proj.weight'
    want = tuple(enc.patch_embed.proj.weight.shape)
    if key in state and tuple(state[key].shape) != want:
        old = tuple(state[key].shape)
        if old[:2] != want[:2]:
            raise ValueError(f'vision_3d geometry: checkpoint patch kernel {old} vs model {want}: channel mismatch')
        state[key] = resample_patch_kernel(state[key], want[2], want[3])
        logger.info(f'vision_3d: checkpoint patch kernel {old} resampled to {want} (encoder re-patched).')
    if isinstance(getattr(enc, 'merger', None), TwoStageMerger):
        flat = [k for k in state if k.startswith('encoder.merger.') and not k.startswith('encoder.merger.stage')]
        for k in flat:
            state['encoder.merger.stage1.' + k[len('encoder.merger.'):]] = state.pop(k)
        if flat:
            logger.info(f'vision_3d: checkpoint merger ({len(flat)} tensors) loaded as stage1 of the two-stage '
                        'merger; stage2 keeps its averaging init.')
    return state
