"""Distance-aware coordinate loss for `"bbox_3d": [z0, z1, x0, y0, x1, y1]` answers (0-1000 integers written
digit by digit -- Qwen tokenizers emit every digit as its own token).

Cross-entropy on a coordinate digit is blind to distance: predicting 900 for a GT 200 costs the same as 300. Here
each GT digit position is scored by the EXPECTED absolute value error its predicted distribution implies,
teacher-forced on the GT prefix (so the error of a single-digit deviation is exact, no carries):

    loss_digit = (place / 100) * sum_d p(d) * |d - d_gt|      p = softmax over the ten digit tokens only

place = 100 / 10 / 1 (1000 for a leading thousands digit), so a hundreds digit off by 3 costs 3.0, a tens digit off
by 3 costs 0.3. Summed over digit tokens and divided by the same token count as the LM loss, it acts as an extra
per-token loss that grows with the distance to the GT coordinate. Also returns the teacher-forced expected
|value error| per coordinate (0-1000 units) as a monitoring metric.
"""
import re
from typing import Dict, List, Sequence, Tuple

import torch

BBOX = re.compile(r'"bbox_3d"\s*:\s*\[([^\]\[]*)\]')
NUM = re.compile(r'(\d+)(?:\.\d+)?')       # integer part scored; a '.0' decimal tail is skipped


def digit_token_ids(tokenizer) -> List[int]:
    """Token ids of '0'..'9' (each must be a single token)."""
    ids = []
    for d in '0123456789':
        t = tokenizer.encode(d, add_special_tokens=False)
        if len(t) != 1:
            raise ValueError(f'coord_dist_loss: digit {d!r} is not a single token ({t}).')
        ids.append(int(t[0]))
    return ids


def coord_digit_targets(label_row: Sequence[int], id2str, digit_ids: Sequence[int],
                        with_box: bool = False) -> List[Tuple[int, ...]]:
    """For one sample's label ids (-100 = ignored): every digit token inside a bbox_3d array of the supervised
    text -> (label position j, gt digit 0-9, place value, number index). Numbers whose digits are not exactly one
    token each are skipped. with_box=True appends (box index, slot 0-5) -- slot -1 when that box does not have
    six fully-scored numbers (it is then left out of the box-overlap loss)."""
    d2v = {int(t): i for i, t in enumerate(digit_ids)}
    pos, text, c2p = [], [], []
    for j, t in enumerate(label_row):
        t = int(t)
        if t == -100:
            continue
        s = id2str(t)
        for _ in s:
            c2p.append(j)
        text.append(s)
        pos.append(j)
    text = ''.join(text)
    out, n_idx = [], 0
    for box_i, m in enumerate(BBOX.finditer(text)):
        nums = list(NUM.finditer(m.group(1)))
        this, complete = [], len(nums) == 6
        for slot, nm in enumerate(nums):
            a, b = m.start(1) + nm.start(1), m.start(1) + nm.end(1)
            toks = [c2p[c] for c in range(a, b)]
            if len(set(toks)) != b - a or any(int(label_row[j]) not in d2v for j in toks):
                n_idx += 1
                complete = False
                continue
            L = b - a
            for k, j in enumerate(toks):
                this.append([j, d2v[int(label_row[j])], 10 ** (L - 1 - k), n_idx, box_i, slot])
            n_idx += 1
        for t in this:
            if not complete:
                t[5] = -1
            out.append(tuple(t) if with_box else tuple(t[:4]))
    return out


def coord_dist_terms(h: torch.Tensor, digit_w: torch.Tensor, tgt: torch.Tensor, place: torch.Tensor,
                     number: torch.Tensor, digit_b: torch.Tensor = None) -> Dict[str, torch.Tensor]:
    """h (N, H) hidden states that PREDICT the N GT digits; digit_w (10, H) lm_head rows of '0'..'9'.
    Returns {'sum': sum_n (place/100) E|d-d*| (differentiable), 'mae': mean over numbers of sum_digits place*E|d-d*|
    (0-1000 units, detached), 'n_numbers'}."""
    logits = h.float() @ digit_w.float().t()
    if digit_b is not None:
        logits = logits + digit_b.float()
    p = logits.softmax(-1)                                                    # (N, 10)
    dist = (torch.arange(10, device=h.device, dtype=p.dtype)[None, :] - tgt.to(p.dtype)[:, None]).abs()
    e = (p * dist).sum(-1)                                                    # expected |digit error|
    w = place.to(p.dtype)
    s = ((w / 100.0) * e).sum()
    with torch.no_grad():
        per_num = torch.zeros(int(number.max()) + 1 if number.numel() else 0, device=h.device, dtype=p.dtype)
        per_num.index_add_(0, number.long(), w * e)
        seen = torch.zeros_like(per_num).index_add_(0, number.long(), torch.ones_like(e)) > 0
        mae = per_num[seen].mean() if seen.any() else torch.zeros((), device=h.device)
    return {'sum': s, 'mae': mae, 'n_numbers': int(seen.sum()) if number.numel() else 0, 'p': p}


def _box_overlap(pred: torch.Tensor, gt: torch.Tensor, mode: str) -> torch.Tensor:
    """pred, gt (B, 6) [z0, z1, x0, y0, x1, y1] in [0, 1]. Returns per-box 'dice' = 2|A&B| / (|A| + |B|) or
    'giou' (IoU - |C \\ (A u B)| / |C|, C = enclosing box). The predicted box is made valid per axis (min/max)."""
    def axes(b):
        return [(torch.minimum(b[:, i], b[:, j]), torch.maximum(b[:, i], b[:, j])) for i, j in ((0, 1), (2, 4), (3, 5))]
    pa, ga = axes(pred), axes(gt)
    inter = torch.ones_like(pred[:, 0]); vp = torch.ones_like(inter); vg = torch.ones_like(inter); enc = torch.ones_like(inter)
    for (p0, p1), (g0, g1) in zip(pa, ga):
        inter = inter * (torch.minimum(p1, g1) - torch.maximum(p0, g0)).clamp(min=0)
        vp = vp * (p1 - p0)
        vg = vg * (g1 - g0)
        enc = enc * (torch.maximum(p1, g1) - torch.minimum(p0, g0))
    eps = 1e-9
    if mode == 'dice':
        return 2 * inter / (vp + vg + eps)
    union = vp + vg - inter
    return inter / (union + eps) - (enc - union) / (enc + eps)


def coord_box_terms(p: torch.Tensor, tgt: torch.Tensor, place: torch.Tensor, number: torch.Tensor,
                    box: torch.Tensor, slot: torch.Tensor, mode: str = 'dice') -> Dict[str, torch.Tensor]:
    """Box-overlap loss on the LM's own coordinates. p (N, 10) digit probabilities at the N GT digit positions
    (teacher-forced), tgt/place/number as in coord_dist_terms, box (N,) global box id, slot (N,) 0-5 (-1 = skip).
    Each coordinate's soft value = sum_digits place * E[digit] (differentiable soft-argmax, 0-1000); the six soft
    values of a box form the predicted box, scored against the GT box by Dice (or GIoU). Note: Dice (and IoU) give
    NO gradient while the boxes do not overlap; 'giou' does, and the distance loss covers far boxes either way.
    Returns {'sum': sum over boxes of (1 - overlap), 'overlap': mean overlap (detached), 'n_boxes'}."""
    keep = slot >= 0
    if not bool(keep.any()):
        z = p.sum() * 0.0
        return {'sum': z, 'overlap': z.detach(), 'n_boxes': 0}
    p, tgt, place, number, box, slot = p[keep], tgt[keep], place[keep], number[keep], box[keep], slot[keep]
    digits = torch.arange(10, device=p.device, dtype=p.dtype)
    ev = (p * digits[None, :]).sum(-1) * place.to(p.dtype)                 # soft value contribution per digit
    gv = tgt.to(p.dtype) * place.to(p.dtype)
    ub, binv = torch.unique(box, return_inverse=True)
    nb = ub.numel()
    pred = torch.zeros(nb, 6, device=p.device, dtype=p.dtype).index_put_((binv, slot.long()), ev, accumulate=True)
    gt = torch.zeros(nb, 6, device=p.device, dtype=p.dtype).index_put_((binv, slot.long()), gv, accumulate=True)
    ov = _box_overlap(pred / 1000.0, gt / 1000.0, mode)
    return {'sum': (1.0 - ov).sum(), 'overlap': ov.detach().mean(), 'n_boxes': int(nb)}
