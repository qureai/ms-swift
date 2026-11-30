# Copyright (c) ModelScope Contributors. All rights reserved.
"""B1 (GROUNDING_3D.md): real 3D M-RoPE positions for the slow-fast FAST <video> tokens.

Default (off): the template emits the synthetic grid `[1, 2, 2N]`, so the N fast tokens get t=h=start and
w = start..start+N-1 -- a 1D ramp; the LLM never sees the (Tf, Hf, Wf) structure of the pooled volume.

On (`--vision_3d_fast_rope_3d true`): the template emits `[Tf, m*Hf, m*Wf]` and the host model's
`get_rope_index` is replaced, ON THE INSTANCE, by `volume_get_rope_index`. Upstream Qwen3.5 splits every
video grid into Tf one-frame grids (it separates frames with timestamp tokens), which breaks for our ONE
contiguous block of Tf*Hf*Wf tokens. The override is identical to upstream except that a contiguous video
group consumes ONE (unsplit) grid row -> positions (start+z, start+y, start+x) in gt-major order (the order
`fast_pool_3d` emits), and the text after it resumes at start + max(Tf, Hf, Wf). With the legacy grid
[1, 2, 2N] it reproduces upstream exactly, and image/text positions are untouched.

The instance (not the collator) is patched so swift's collator (`_get_position_ids` -> get_rope_index) and
HF generation prefill (`compute_3d_position_ids` / `_prepare_position_ids_for_generation`) agree.
"""
import itertools
import math
import types
from typing import Sequence, Union

import torch
import torch.nn as nn


def fast_video_grid_thw(fast_grid: Union[str, Sequence[int]], spatial_merge_size: int = 2) -> list:
    """`video_grid_thw` row for a volume whose fast grid is (Tf, Hf, Wf): [Tf, m*Hf, m*Wf] (Tf*Hf*Wf tokens)."""
    fg = fast_grid.split(',') if isinstance(fast_grid, str) else fast_grid
    tf, hf, wf = (int(x) for x in fg)
    m = int(spatial_merge_size)
    return [tf, m * hf, m * wf]


def _mm_token_type_ids(model, input_ids):
    cfg = model.config
    out = torch.zeros_like(input_ids)
    for tid, val in ((getattr(cfg, 'image_token_id', None), 1), (getattr(cfg, 'video_token_id', None), 2)):
        if tid is not None:
            out[input_ids == int(tid)] = val
    return out


def crop_lattice_position_ids(start: int, layout, device=None) -> torch.Tensor:
    """PS3 inline crops (`--vision_3d_ps3_inline`): (3, K*t*h*w) positions laying each of the K crops out as its own
    (t, h, w) lattice in gt-major order (the crop encoder's token order), crop k starting at start + k*max(t,h,w).
    Fixed slots: which region a crop shows is decided inside the forward, after position ids are built; its exact
    volume location reaches the LLM through the crop token embedding (Vision3DBackbone.ps3_inline_pos)."""
    k, t, h, w = (int(x) for x in layout)
    z, y, x = torch.meshgrid(torch.arange(t, device=device), torch.arange(h, device=device),
                             torch.arange(w, device=device), indexing='ij')
    one = torch.stack([z.flatten(), y.flatten(), x.flatten()])                      # (3, t*h*w)
    step = max(t, h, w)
    return torch.cat([one + start + i * step for i in range(k)], dim=1)


def volume_get_rope_index(model, input_ids: torch.LongTensor, mm_token_type_ids=None, image_grid_thw=None,
                          video_grid_thw=None, attention_mask=None, crop_layout=None, **kwargs):
    """Drop-in for Qwen3_5Model.get_rope_index (same args/returns) treating each video group as ONE volume.
    crop_layout (K, t, h, w) (PS3 inline crops): a video group longer than its fast grid carries K crop lattices
    after the fast tokens (`crop_lattice_position_ids`); text resumes after them."""
    if mm_token_type_ids is None:
        mm_token_type_ids = _mm_token_type_ids(model, input_ids)
    m = int(model.config.vision_config.spatial_merge_size)
    position_ids = torch.zeros(3, input_ids.shape[0], input_ids.shape[1], dtype=input_ids.dtype,
                               device=input_ids.device)
    grid_iters = {
        1: iter(image_grid_thw) if image_grid_thw is not None else None,
        2: iter(video_grid_thw) if video_grid_thw is not None else None,
    }
    deltas = []
    for b, ids in enumerate(input_ids):
        types_ = mm_token_type_ids[b]
        if attention_mask is not None:
            keep = attention_mask[b].bool()
            ids, types_ = ids[keep], types_[keep]
        groups = []
        for key, grp in itertools.groupby(enumerate(types_.tolist()), lambda x: x[1]):
            grp = list(grp)
            groups.append((key, grp[0][0], grp[-1][0] + 1))
        cur, parts = 0, []
        for kind, s, e in groups:
            if kind == 0:
                parts.append(torch.arange(e - s, device=input_ids.device).view(1, -1).expand(3, -1) + cur)
                cur += e - s
                continue
            g = next(grid_iters[kind])
            parts.append(model.get_vision_position_ids(cur, g, 1, m, device=input_ids.device))
            if kind == 2:                                      # volume: advance past the whole 3D extent
                n_fast = int(g[0]) * (int(g[1]) // m) * (int(g[2]) // m)
                cur += max(int(g[0]), int(g[1]) // m, int(g[2]) // m)
                if e - s > n_fast:                             # PS3 inline crop tokens follow the fast grid
                    if crop_layout is None or e - s - n_fast != math.prod(int(x) for x in crop_layout):
                        raise ValueError(f'vision_3d rope: video group of {e - s} tokens != fast {n_fast} + inline '
                                         f'crops {crop_layout}')
                    parts.append(crop_lattice_position_ids(cur, crop_layout, device=input_ids.device))
                    cur += int(crop_layout[0]) * max(int(x) for x in crop_layout[1:])
            else:                                              # image: upstream rule
                cur += max(int(g[1]), int(g[2])) // m
        pos = torch.cat(parts, dim=1).reshape(3, -1)
        if attention_mask is not None:
            position_ids[:, b, attention_mask[b].bool()] = pos.to(position_ids.device)
        else:
            position_ids[:, b] = pos.to(position_ids.device)
        deltas.append(pos.max() + 1 - len(ids))
    return position_ids, torch.tensor(deltas, device=input_ids.device).unsqueeze(1)


def install_volume_rope(model: nn.Module, crop_layout=None) -> int:
    """Patch `get_rope_index` on every submodule (incl. `model`) that owns both `get_rope_index` and
    `get_vision_position_ids` (Qwen3.5's inner `Qwen3_5Model`). Instance-level only; idempotent.
    crop_layout (K, t, h, w): PS3 inline crop lattices after each volume's fast grid (None = off).
    Returns the number of modules newly patched."""
    n = 0
    for mod in model.modules():
        if not (hasattr(mod, 'get_rope_index') and hasattr(mod, 'get_vision_position_ids')):
            continue
        if getattr(mod.get_rope_index, '_volume_rope', False):
            continue

        def _patched(self, *args, **kwargs):
            kwargs.setdefault('crop_layout', crop_layout)
            return volume_get_rope_index(self, *args, **kwargs)

        _patched._volume_rope = True
        _patched._crop_layout = crop_layout
        mod.get_rope_index = types.MethodType(_patched, mod)
        n += 1
    return n
