# Copyright (c) ModelScope Contributors. All rights reserved.
"""Grounding attention loss (06-Nov): teach the LLM WHERE to look when it writes box coordinates.

Diagnosis (infer_eval/deepdive_cropfix_ck700, why_cropfix_ck700): the coordinate-digit queries of the LLM put ~1%
of their attention on the 5.6k visual tokens and, inside that, the share on the tokens covering the GT finding is
at chance (0.029 vs 0.032) -- for the fast grid AND the PS3 crops. Free generation does not localise at all. The box
head, which gets a direct "attend inside the box" loss over the same visual tokens, reaches 63% in-box attention.
Next-token CE on digits never rewards looking at the right place; this loss does, inside the LLM itself.

Per supervised full-attention layer l and coordinate query q (the token BEFORE each digit of a `"bbox_3d": [...]`
number -- its hidden state predicts that digit), with V = the sample's visual tokens (fast cells + inline crop
tokens) and IN = the visual tokens whose extent overlaps the GT box of that array:

    r_h   = sum_{k in IN} a_h(q,k) / sum_{k in V} a_h(q,k)          (share of head h's VISUAL attention in the box)
    L_in  = -log( mean_h r_h )                                       (mean in probability space: a few heads may
                                                                      specialise, the rest keep their jobs)
    L_vis = relu( log(vis_floor) - log(mean_h sum_{k in V} a_h(q,k)) )   (optional hinge: don't ignore vision)

loss = mean over (layer, query) of L_in + L_vis.  Attention logits are recomputed for the query rows only from the
post-RoPE q/k that `RopeQKCapture` grabs inside the attention forward (so they stay in the autograd graph: the
gradient reaches the LLM's q/k projections at the digit positions AND the visual token embeddings / encoder).

Off unless the trainer is given --vision_3d_ground_attn_lambda > 0. Nothing here has parameters.
"""
import random
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import torch

_ARRAY_RE = re.compile(r'"bbox(?:_3d)?"\s*:\s*\[([^\]\[]*)\]')
_NUM_RE = re.compile(r'(\d+)(?:\.\d+)?')          # a coordinate; the float tail ("188.0") is not supervised


# ---------------------------------------------------------------------------------- queries (CPU) ----
def coord_query_targets(ids: Sequence[int], tokenizer, valid: Optional[Sequence[bool]] = None,
                        numbers: str = 'all', box_fmt: Optional[str] = None, target: str = 'remaining'):
    """Coordinate queries of every 6-number `"bbox_3d": [...]` array in the `valid` (label) tokens, with the GT
    box(es) each query should attend to.

    Returns (boxes, queries): boxes = [[z0,z1,x0,y0,x1,y1] in [0,1]] per array (text order); queries =
    [(position, [array indices], is_choice)]. A query position is the token BEFORE a digit token (its hidden state
    predicts that digit). target='own': the array's own box. target='remaining' (order-free, anti-loop): every array
    of the SAME answer that is not written yet (this one or a later one) and is consistent with everything already
    written in this array -- same earlier numbers and the digits of the current number so far. So the query that
    starts a new box (first digit of z0) is pointed at all unwritten findings, never at the boxes already written,
    and the target narrows to one box as soon as the written prefix identifies it. is_choice = more than one
    candidate. numbers='first3' supervises only the first three numbers. Contiguous valid runs (assistant turns)
    are separate answers."""
    from swift.utils.ct_boxes import values_to_corners
    n = len(ids)
    valid = [True] * n if valid is None else [bool(x) for x in valid]
    boxes, queries, seen, i = [], [], set(), 0
    while i < n:
        if not valid[i]:
            i += 1
            continue
        j = i
        while j < n and valid[j]:
            j += 1
        pieces = [tokenizer.decode([int(t)]) for t in ids[i:j]]
        text, owner = '', []
        for k, p in enumerate(pieces):
            text += p
            owner += [i + k] * len(p)
        arrs = []
        for m in _ARRAY_RE.finditer(text):
            nums = list(_NUM_RE.finditer(m.group(1)))
            if len(nums) != 6:
                continue
            v = [float(x.group(0)) for x in nums]
            arrs.append((m, nums, [min(1.0, max(0.0, x / 1000.0)) for x in values_to_corners(v, box_fmt)]))
        base = len(boxes)
        boxes += [b for _m, _n, b in arrs]
        strs = [[x.group(1) for x in nums] for _m, nums, _b in arrs]
        for ai, (m, nums, _b) in enumerate(arrs):
            for ni, nm in enumerate(nums[:3] if numbers == 'first3' else nums):
                for d, c in enumerate(range(m.start(1) + nm.start(1), m.start(1) + nm.end(1))):
                    t = owner[c]
                    if t - 1 < 0 or (t - 1) in seen:
                        continue
                    seen.add(t - 1)
                    if target == 'remaining':
                        pre = strs[ai][ni][:d]
                        cand = [base + aj for aj in range(ai, len(arrs))
                                if strs[aj][:ni] == strs[ai][:ni] and strs[aj][ni].startswith(pre)]
                    else:
                        cand = [base + ai]
                    queries.append((t - 1, cand, len(cand) > 1))
        i = j
    return boxes, queries


def coord_queries_from_ids(ids: Sequence[int], tokenizer, valid: Optional[Sequence[bool]] = None,
                           numbers: str = 'all', box_fmt: Optional[str] = None) -> List[Tuple[List[int], List[float]]]:
    """[(query positions, GT box)] per array, own-box targets (see `coord_query_targets`)."""
    boxes, queries = coord_query_targets(ids, tokenizer, valid, numbers, box_fmt, target='own')
    return [(sorted(p for p, c, _ in queries if c == [a]), b) for a, b in enumerate(boxes)]


def overlap_mask(coords: torch.Tensor, half: torch.Tensor, box: Sequence[float]) -> torch.Tensor:
    """(V,) bool: visual tokens (centre `coords` (V,3) z,y,x and half-extent `half` (V,3), [0,1]) whose extent
    overlaps box [z0,z1,x0,y0,x1,y1]."""
    z0, z1, x0, y0, x1, y1 = (float(x) for x in box)
    lo, hi = coords - half, coords + half
    return ((hi[:, 0] >= z0) & (lo[:, 0] <= z1) & (hi[:, 1] >= y0) & (lo[:, 1] <= y1)
            & (hi[:, 2] >= x0) & (lo[:, 2] <= x1))


# ---------------------------------------------------------------------------------- q/k capture ----
class RopeQKCapture:
    """Grabs the post-RoPE (q, k) of selected full-attention decoder layers during an ARMED forward by wrapping the
    modeling module's `apply_rotary_pos_emb` (looked up at call time by the attention forward). One capture per
    layer per arm (activation-checkpoint recomputes in backward run disarmed). Install once."""

    def __init__(self, model, layers: Sequence[int] = ()):
        dec = None                                   # the LONGEST list of decoder layers (self_attn / linear_attn)
        for _n, mod in model.named_modules():
            if isinstance(mod, torch.nn.ModuleList) and len(mod) >= 2 and all(
                    hasattr(l, 'self_attn') or hasattr(l, 'linear_attn') for l in mod) and (dec is None or len(mod) > len(dec)):
                dec = mod
        if dec is None:
            raise ValueError('ground_attn: no decoder layer list found on the model.')
        full = [i for i, l in enumerate(dec) if hasattr(l, 'self_attn')]
        self.layers = [i for i in (layers or full) if i in full]
        if not self.layers:
            raise ValueError(f'ground_attn: none of the requested layers {list(layers)} are full-attention ({full}).')
        attn = dec[self.layers[0]].self_attn
        self.scaling = float(getattr(attn, 'scaling', attn.head_dim ** -0.5))
        self.mod = sys.modules[type(attn).__module__]
        self.orig = self.mod.apply_rotary_pos_emb
        self.armed, self.cur, self.qk = False, None, {}
        cap = self

        def _wrap(q, k, cos, sin, *a, **kw):
            q2, k2 = cap.orig(q, k, cos, sin, *a, **kw)
            if cap.armed and cap.cur is not None and cap.cur not in cap.qk:
                cap.qk[cap.cur] = (q2, k2)
            return q2, k2
        _wrap._ground_attn = True
        self.mod.apply_rotary_pos_emb = _wrap
        for i in self.layers:
            dec[i].self_attn.register_forward_pre_hook(lambda m, a, i=i: setattr(cap, 'cur', i))
            dec[i].self_attn.register_forward_hook(lambda m, a, o: setattr(cap, 'cur', None))

    def arm(self):
        self.qk, self.armed = {}, True

    def disarm(self):
        self.armed, self.cur = False, None

    def clear(self):
        self.qk, self.armed, self.cur = {}, False, None


# ---------------------------------------------------------------------------------- the loss ----
def ground_attn_terms(q: torch.Tensor, k: torch.Tensor, qpos: torch.Tensor, vis_pos: torch.Tensor,
                      in_mask: torch.Tensor, key_valid: Optional[torch.Tensor], scaling: float,
                      vis_floor: float = 0.0, eps: float = 1e-6) -> Dict[str, torch.Tensor]:
    """One sample, one layer. q (nh, L, hd) / k (nkv, L, hd) post-RoPE; qpos (Q,) query rows; vis_pos (V,) visual
    key positions; in_mask (Q, V) bool = key inside the GT box of that query's array; key_valid (L,) bool (padding).
    Returns per-query loss (Q,) and metrics (in-box share of visual attention, visual share, chance)."""
    nh, nkv = q.shape[0], k.shape[0]
    qs = q[:, qpos].float()                                                         # (nh, Q, hd)
    kk = k.float().repeat_interleave(nh // nkv, dim=0) if nkv != nh else k.float()  # (nh, L, hd)
    logits = (qs @ kk.transpose(-1, -2)) * scaling                                  # (nh, Q, L)
    L = kk.shape[1]
    allowed = torch.arange(L, device=q.device)[None, :] <= qpos[:, None]          # causal (Q, L)
    if key_valid is not None:
        allowed = allowed & key_valid[None, :].to(q.device)
    neg = torch.finfo(logits.dtype).min
    logits = logits.masked_fill(~allowed[None], neg)
    lse_all = logits.logsumexp(-1)                                                  # (nh, Q)
    vl = logits[:, :, vis_pos]                                                      # (nh, Q, V)
    lse_vis = vl.logsumexp(-1)
    lse_in = vl.masked_fill(~in_mask[None], neg).logsumexp(-1)
    log_r = lse_in - lse_vis                                                        # log share inside, per head
    log_mean_r = log_r.logsumexp(0) - torch.log(torch.tensor(float(nh), device=q.device))
    loss = -log_mean_r.clamp(min=float(torch.log(torch.tensor(eps))))
    log_vis = (lse_vis - lse_all).logsumexp(0) - torch.log(torch.tensor(float(nh), device=q.device))
    if vis_floor > 0:
        loss = loss + torch.relu(float(torch.log(torch.tensor(vis_floor))) - log_vis)
    return {'loss': loss, 'in_share': log_mean_r.exp().detach(), 'vis_share': log_vis.exp().detach(),
            'chance': (in_mask.float().sum(-1) / in_mask.shape[1]).detach()}


def visual_geometry(bb, n_vis: int, vol_idx: int, device) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """(coords (V,3), half (V,3)) in [0,1] of one volume's <video> tokens in sequence order: the fast grid, then the
    inline crop tokens (when inline). None if the counts don't match (no / multi volume)."""
    from .backbone import grid_token_coords, grid_token_half
    g = tuple(int(x) for x in bb.fast_grid)
    nf = g[0] * g[1] * g[2]
    c, h = grid_token_coords(g, device=device), grid_token_half(g, nf, device=device)
    if getattr(bb, 'ps3_inline', False):
        cc, ch = getattr(bb, '_ps3_crop_coords', None), getattr(bb, '_ps3_crop_half', None)
        if not cc or vol_idx >= len(cc):
            return None
        c = torch.cat([c, cc[vol_idx].to(device).float()], 0)
        h = torch.cat([h, ch[vol_idx].to(device).float()], 0)
    if c.shape[0] != n_vis:
        return None
    return c, h


def stash_items(bb, tokenizer, input_ids: torch.Tensor, valid: torch.Tensor, video_token_id: int,
                attention_mask: Optional[torch.Tensor] = None, numbers: str = 'all', max_queries: int = 64,
                seed: int = 0, target: str = 'remaining') -> list:
    """Per sample with a volume and >=1 box array: (b, qpos (Q,), vis_pos (V,), in_mask (Q,V), key_valid (L,)).
    in_mask = union of the query's target boxes. Choice queries (several candidate boxes: where the model decides
    which finding to write next) are always kept; the rest are subsampled to `max_queries`. Volumes are matched to
    samples in order (one CT volume per sample)."""
    B, L = input_ids.shape
    ids_l, valid_l = input_ids.tolist(), valid.tolist()
    rng = random.Random(seed)
    items, vol = [], 0
    for b in range(B):
        vpos = (input_ids[b] == video_token_id).nonzero().flatten()
        if vpos.numel() == 0:
            continue
        vi = vol
        vol += 1
        boxes, queries = coord_query_targets(ids_l[b], tokenizer, valid_l[b], numbers=numbers, target=target)
        queries = [q for q in queries if q[0] > int(vpos[-1])]
        if not queries:
            continue
        geo = visual_geometry(bb, int(vpos.numel()), vi, input_ids.device)
        if geo is None:
            continue
        coords, half = geo
        choice = [q for q in queries if q[2]]
        rest = [q for q in queries if not q[2]]
        k = max(0, max_queries - len(choice))
        if len(rest) > k:
            rest = rng.sample(rest, k)
        sel = sorted(choice + rest)
        masks = torch.stack([overlap_mask(coords, half, box) for box in boxes])            # (n_arrays, V)
        in_mask = torch.stack([masks[c].any(0) for _p, c, _ch in sel])
        qpos = torch.tensor([p for p, _c, _ch in sel], device=input_ids.device)
        kv = attention_mask[b].bool() if attention_mask is not None and attention_mask.dim() == 2 else None
        items.append((b, qpos, vpos, in_mask, kv))
    return items


def compute_loss(cap: RopeQKCapture, items: list, vis_floor: float = 0.0):
    """Mean grounding-attention loss over (layer, query) + metrics. None when nothing was captured / no items."""
    if not items or not cap.qk:
        return None, {}
    losses, ins, viss, chs, per_sample = [], [], [], [], {}
    for b, qpos, vpos, in_mask, kv in items:
        s_in = []
        for li in cap.layers:
            if li not in cap.qk:
                continue
            q, k = cap.qk[li]
            t = ground_attn_terms(q[b], k[b], qpos.to(q.device), vpos.to(q.device), in_mask.to(q.device),
                                  kv, cap.scaling, vis_floor)
            losses.append(t['loss'])
            ins.append(t['in_share'])
            viss.append(t['vis_share'])
            chs.append(t['chance'])
            s_in.append(t['in_share'])
        if s_in:
            per_sample[b] = {'in_share': torch.cat(s_in).mean(), 'chance': in_mask.float().mean()}
    if not losses:
        return None, {}
    return torch.cat(losses).mean(), {'in_share': torch.cat(ins).mean(), 'vis_share': torch.cat(viss).mean(),
                                      'chance': torch.cat(chs).mean(), 'n': sum(x.numel() for x in losses),
                                      'per_sample': per_sample}


# ---------------------------------------------------------------------------------- spatial frame ----
def spatial_crop_positions(start: torch.Tensor, crop_coords: torch.Tensor, fast_grid: Sequence[int]) -> torch.Tensor:
    """(3, N) float M-RoPE positions for inline crop tokens IN THE FAST GRID'S FRAME: a token at normalised (z,y,x)
    sits where a fast cell centred there would (fast cell i of an axis with n cells is centred at (i+0.5)/n and has
    position start+i), i.e. start + c*n - 0.5 -- fractional, between the fast cells it covers. `start` (3,) = the
    position of fast cell (0,0,0)."""
    n = torch.tensor([float(x) for x in fast_grid], device=crop_coords.device)
    return (start.to(crop_coords.device).float()[:, None] + (crop_coords.float() * n[None, :] - 0.5).T)
