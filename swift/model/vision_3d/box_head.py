# Copyright (c) ModelScope Contributors. All rights reserved.
"""Optional 3D box head for the slow-fast CT VLM (`--vision_3d_box_head`; off => nothing here runs).

Why: the LLM writes boxes as 18 text digits, and the only token set fine enough to localise a nodule (the slow
tokens / PS3 crops) reaches it only through the cross-attention. This head gives box supervision a DIRECT path:

  * a QUERY = the LLM's final (post-norm) hidden state at the token that opens each `"bbox_3d": [` array -- i.e.
    the state that is about to write that box ("which box comes next" is already decided there);
  * POINTER attention of the query over the volume's slow tokens (+ PS3 crop tokens), whose keys/values carry
    each token's (z, y, x) as Fourier features; the attention-weighted CENTROID of the token centres is the box
    centre estimate, refined by a bounded offset, and the box size is regressed by an MLP;
  * loss = 5 * L1(centre, size) + 2 * (1 - GIoU3D)  [DETR weights]  + attn_lambda * -log(attention mass on the
    tokens that overlap the GT box)  -> a direct localisation signal into the head, the slow tokens / encoder and
    (through the query) the LLM.

Training: the template finds the query positions from input_ids/labels (`box_queries_from_ids`), a hook on the
last decoder layer captures the final hidden state, and the trainer adds `lambda * loss` (`backbone.box_head_loss`).
Inference: `refine_response_boxes` re-reads a generated answer teacher-forced and replaces every box's digits with
the head's prediction (two-pass decode). Box layout everywhere is [z0, z1, x0, y0, x1, y1] (0-1000 in text,
0-1 inside); token coordinates are (z, y, x) in [0, 1].
"""
import math
import re
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .slowfast import coord_feature_dim, coord_features

_ARRAY_RE = re.compile(r'"bbox(?:_3d)?"\s*:\s*\[([^\]\[]*)\]')


# ------------------------------------------------------------------ query positions (pure python, CPU) ----
def box_queries_from_ids(ids: Sequence[int], tokenizer, valid: Optional[Sequence[bool]] = None,
                         with_label: bool = False) -> List[Tuple]:
    """[(position, [z0,z1,x0,y0,x1,y1] in [0,1])] for every 6-number `"bbox_3d": [...]` array in the tokens at
    `valid` positions (all when None), in text order. `position` is the token holding the array's '[' -- its
    hidden state predicts the first coordinate digit. Contiguous valid runs (one per assistant turn) are decoded
    separately. with_label=True adds a third element, the match group "<run>:<label>" (box_label), used by the
    Hungarian box-head loss to permute targets only among same-label boxes of the same answer."""
    n = len(ids)
    valid = [True] * n if valid is None else [bool(x) for x in valid]
    out, i, run = [], 0, 0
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
        for m in _ARRAY_RE.finditer(text):
            try:
                v = [float(x) for x in m.group(1).split(',')]
            except ValueError:
                continue
            if len(v) != 6:
                continue
            from swift.utils.ct_boxes import values_to_corners        # text layout (CT_BOX_FORMAT) -> corners
            item = (owner[m.start(1) - 1], [min(1.0, max(0.0, x / 1000.0)) for x in values_to_corners(v)])
            out.append(item + (f'{run}:{box_label(text, m)}',) if with_label else item)
        i = j
        run += 1
    return out


_LABEL_AFTER = re.compile(r'\s*,?\s*"label"\s*:\s*"([^"]*)"')
_KEY_BEFORE = re.compile(r'"([^"]+)"\s*:\s*\{[^{}]*$')


def box_label(text: str, m) -> str:
    """Label of the box array matched by `m`: the `"label"` right after it (list items), else the key of the
    enclosing object (CAC per-vessel `"RCA": {... "bbox_3d": [..]}`), else ''."""
    a = _LABEL_AFTER.match(text, m.end())
    if a:
        return a.group(1).strip().lower()
    b = _KEY_BEFORE.search(text[:m.start()])
    return b.group(1).strip().lower() if b else ''


def hungarian_targets(centre: torch.Tensor, size: torch.Tensor, tgt: torch.Tensor, groups: Sequence[str]) -> torch.Tensor:
    """Re-assign targets among same-group queries by minimum-cost matching (DETR-style set loss): within each
    group the predicted boxes are paired with that group's GT boxes so that sum(5*L1 + 2*(1-GIoU)) is minimal,
    on detached predictions. Returns tgt permuted to the matching (rows of a single-box group are unchanged)."""
    from scipy.optimize import linear_sum_assignment
    out = tgt.clone()
    tc, ts = box_to_center_size(tgt.float())
    ts = ts.clamp(min=1e-3)
    c, s = centre.detach().float(), size.detach().float()
    by = {}
    for k, g in enumerate(groups):
        by.setdefault(g, []).append(k)
    for idx in by.values():
        if len(idx) < 2:
            continue
        ii = torch.tensor(idx, device=tgt.device)
        pc, ps, gc, gs = c[ii], s[ii], tc[ii], ts[ii]
        l1 = (pc[:, None] - gc[None]).abs().sum(-1) + (ps[:, None] - gs[None]).abs().sum(-1)
        n = len(idx)
        _, giou = giou3d(pc[:, None].expand(n, n, 3).reshape(-1, 3), ps[:, None].expand(n, n, 3).reshape(-1, 3),
                         gc[None].expand(n, n, 3).reshape(-1, 3), gs[None].expand(n, n, 3).reshape(-1, 3))
        cost = (5.0 * l1 + 2.0 * (1 - giou.view(n, n))).cpu().numpy()
        r, col = linear_sum_assignment(cost)
        out[ii[torch.as_tensor(r, device=tgt.device)]] = tgt[ii[torch.as_tensor(col, device=tgt.device)]]
    return out


def box_to_center_size(box: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """(n, 6) [z0,z1,x0,y0,x1,y1] -> centre (n, 3) and size (n, 3), both (z, y, x)."""
    z0, z1, x0, y0, x1, y1 = box.unbind(-1)
    c = torch.stack([(z0 + z1) / 2, (y0 + y1) / 2, (x0 + x1) / 2], -1)
    s = torch.stack([z1 - z0, y1 - y0, x1 - x0], -1)
    return c, s


def center_size_to_box(c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Inverse of `box_to_center_size`, clamped to [0, 1]."""
    lo, hi = (c - s / 2).clamp(0, 1), (c + s / 2).clamp(0, 1)
    return torch.stack([lo[..., 0], hi[..., 0], lo[..., 2], lo[..., 1], hi[..., 2], hi[..., 1]], -1)


def giou3d(c1, s1, c2, s2, eps: float = 1e-7) -> Tuple[torch.Tensor, torch.Tensor]:
    """(IoU, GIoU) of axis-aligned 3D boxes given as centre/size (..., 3)."""
    lo1, hi1, lo2, hi2 = c1 - s1 / 2, c1 + s1 / 2, c2 - s2 / 2, c2 + s2 / 2
    inter = (torch.minimum(hi1, hi2) - torch.maximum(lo1, lo2)).clamp(min=0).prod(-1)
    v1, v2 = s1.clamp(min=0).prod(-1), s2.clamp(min=0).prod(-1)
    union = v1 + v2 - inter
    iou = inter / (union + eps)
    hull = (torch.maximum(hi1, hi2) - torch.minimum(lo1, lo2)).clamp(min=0).prod(-1)
    return iou, iou - (hull - union) / (hull + eps)


# ------------------------------------------------------------------------------------------ the head ----
class BoxHead(nn.Module):
    """Pointer-attention box regressor: LLM query -> attention over slow tokens (with positions) -> box."""

    def __init__(self, llm_hidden: int, slow_dim: int, dim: int = 512, heads: int = 8, n_freq: int = 8,
                 max_offset: float = 0.25, size_prior: float = 0.03):
        super().__init__()
        if dim % heads:
            raise ValueError(f'BoxHead: dim {dim} must be divisible by heads {heads}')
        self.dim, self.heads, self.n_freq, self.max_offset = int(dim), int(heads), int(n_freq), float(max_offset)
        fd = coord_feature_dim(self.n_freq)
        self.q_norm = nn.LayerNorm(llm_hidden)
        self.q = nn.Linear(llm_hidden, dim)
        self.kv_norm = nn.LayerNorm(slow_dim)
        self.k = nn.Linear(slow_dim, dim)
        self.v = nn.Linear(slow_dim, dim)
        self.k_pos = nn.Linear(fd, dim)
        self.v_pos = nn.Linear(fd, dim)
        self.out = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, 6))
        nn.init.zeros_(self.out[-1].weight)                       # start: centre = attention centroid, size = prior
        with torch.no_grad():
            self.out[-1].bias.zero_()
            self.out[-1].bias[3:] = math.log(size_prior / (1 - size_prior))

    def forward(self, query: torch.Tensor, kv: torch.Tensor, coords: torch.Tensor):
        """query (n, Hllm); kv (T, slow_dim) valid tokens of ONE volume; coords (T, 3).
        -> centre (n, 3), size (n, 3), attention (n, T) averaged over heads (all float32)."""
        n, T, h, d = query.shape[0], kv.shape[0], self.heads, self.dim // self.heads
        dt = self.q.weight.dtype
        pf = coord_features(coords.float(), self.n_freq).to(dt)
        x = self.kv_norm(kv.to(dt))
        k = (self.k(x) + self.k_pos(pf)).view(T, h, d)
        v = (self.v(x) + self.v_pos(pf)).view(T, h, d)
        q = self.q(self.q_norm(query.to(dt))).view(n, h, d)
        logits = torch.einsum('nhd,thd->nht', q.float(), k.float()) / math.sqrt(d)
        a = logits.softmax(-1)                                    # (n, h, T)
        o = torch.einsum('nht,thd->nhd', a, v.float()).reshape(n, self.dim)
        attn = a.mean(1)                                          # (n, T)
        centroid = attn @ coords.float()                          # (n, 3)
        raw = self.out(torch.cat([o.to(dt), q.reshape(n, self.dim)], -1)).float()
        centre = (centroid + self.max_offset * torch.tanh(raw[:, :3])).clamp(0, 1)
        size = torch.sigmoid(raw[:, 3:])
        return centre, size, attn


def box_head_loss_terms(centre, size, attn, tgt_box, coords, half, attn_lambda: float = 1.0):
    """Per-query loss terms (float32) + metrics. tgt_box (n, 6) in [0,1]; coords/half (T, 3)."""
    tc, ts = box_to_center_size(tgt_box.float())
    ts = ts.clamp(min=1e-3)
    l1 = (centre - tc).abs().sum(-1) + (size - ts).abs().sum(-1)
    iou, giou = giou3d(centre, size, tc, ts)
    inside = ((coords[None].float() - tc[:, None]).abs() <= ts[:, None] / 2 + half[None].float()).all(-1)  # (n,T)
    mass = (attn * inside).sum(-1)
    has = inside.any(-1)
    attn_l = -(mass + 1e-6).log() * has
    loss = 5.0 * l1 + 2.0 * (1 - giou) + attn_lambda * attn_l
    return loss, {'iou': iou.detach(), 'attn_in': mass.detach(), 'centre_err': (centre - tc).abs().sum(-1).detach()}


# ----------------------------------------------------------------- capture of the final hidden state ----
def install_box_head_capture(model, backbone) -> bool:
    """Forward hook on the LLM's LAST decoder layer: when the template armed it (`backbone._box_capture_armed`),
    store that layer's RAW output on `backbone._box_hidden` and disarm. The hook must do NO tensor ops: it fires
    inside the gradient-checkpointed layer, and anything it computed there would be saved in the forward but not
    in the (disarmed) recompute -> CheckpointError. The final norm is applied later, outside the checkpointed
    region, by `final_hidden()`. The norm is kept out of the backbone's module registry (it must not enter the
    visual_3d state dict)."""
    tm = None
    for m in model.modules():
        if isinstance(getattr(m, 'layers', None), nn.ModuleList) and hasattr(m, 'norm') and len(m.layers) > 0:
            tm = m
            break
    if tm is None:
        return False
    backbone.__dict__['_box_final_norm'] = tm.norm          # plain attribute, NOT a registered submodule
    backbone._box_capture_armed = False
    backbone._box_hidden = None

    def _hook(mod, inp, out):
        if getattr(backbone, '_box_capture_armed', False):
            backbone._box_hidden = out[0] if isinstance(out, (tuple, list)) else out
            backbone._box_capture_armed = False

    backbone._box_capture_handle = tm.layers[-1].register_forward_hook(_hook)
    return True


def final_hidden(backbone):
    """Post-final-norm hidden state of the captured last-layer output (None if nothing captured)."""
    h = getattr(backbone, '_box_hidden', None)
    norm = backbone.__dict__.get('_box_final_norm')
    if h is None:
        return None
    return norm(h) if norm is not None else h


# --------------------------------------------------------------------------------- inference refine ----
@torch.no_grad()
def refine_response_boxes(model, template, messages: List[dict], videos: List[str], response: str,
                          system: Optional[str] = None):
    """Two-pass decode: re-read `response` teacher-forced (same prompt `messages` + the volume) and replace the
    digits of every 6-number `"bbox_3d": [...]` array with the box head's prediction, in order.
    Returns (refined_response, [boxes 0-1000 ints]) -- the response unchanged when the head is off / no boxes."""
    from swift.infer_engine import InferRequest
    from swift.utils import to_device
    bb = getattr(model, 'visual_3d', None)
    if bb is None or getattr(bb, 'box_head', None) is None:
        return response, []
    msgs = ([{'role': 'system', 'content': system}] if system else []) + list(messages) + \
        [{'role': 'assistant', 'content': response}]
    old_mode = template.mode
    template.set_mode('train')
    try:
        enc = template.encode(InferRequest(messages=msgs, videos=list(videos)))
        batch = to_device(template.data_collator([enc]), next(model.parameters()).device)
        _, kw = template.pre_forward_hook(model, None, dict(batch))
        kw.pop('labels', None)
        model(**kw)
        preds = bb.box_head_predict()
    finally:
        template.set_mode(old_mode)
    boxes = [[int(round(x * 1000)) for x in b] for b in preds]
    it = iter(boxes)

    def _sub(m):
        try:
            v = [float(x) for x in m.group(1).split(',')]
        except ValueError:
            return m.group(0)
        if len(v) != 6:
            return m.group(0)
        b = next(it, None)
        if b is None:
            return m.group(0)
        return m.group(0).replace(m.group(1), ', '.join(str(x) for x in b))

    return _ARRAY_RE.sub(_sub, response), boxes
