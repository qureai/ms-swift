# Copyright (c) ModelScope Contributors. All rights reserved.
"""GT 3D boxes for CT grounding (GROUNDING_3D.md §0): parse them out of the assistant response text and map
them onto a volume's merged token grid.

Box convention (all CT bbox datasets + `infer_eval/merge_iou.py` / `viewer_app2.py`): `[z0, z1, x0, y0, x1,
y1]`, integers 0-1000 = fractions of the volume, z -> slice axis D, x -> width W, y -> height H. Fractions do
not depend on the resize, so the same box applies to the low-res volume, the native volume and any crop.

Dependency-light (torch + re) so the template can import it in dataloader workers.
"""
import os
import re
from typing import Iterable, List, Optional, Sequence, Tuple

import torch

# Channels whose boxes are ANATOMY (organ extents), not findings: excluded from PS3 selection supervision by
# default (the selector should learn "where are the small findings", not "where is the liver").
DEFAULT_EXCLUDE_CHANNELS = ('anat_loc', )

_BOX_RE = re.compile(r'\{[^{}]*"bbox(?:_3d)?"\s*:\s*\[([^\]]*)\][^{}]*\}')
_LABEL_RE = re.compile(r'"(?:label|vessel|name|anatomy|organ)"\s*:\s*"([^"]+)"')


BOX_FORMATS = ('corners', 'center')


def box_format() -> str:
    """Layout of the 6 numbers of a `"bbox_3d"` array in the TEXT (env `CT_BOX_FORMAT`, read at call time so
    dataloader workers and inference scripts agree):
      'corners' (default, THE format of all CT data and every trained checkpoint) : [z0, z1, x0, y0, x1, y1]
      'center'  (unused; parser support only -- do not set for the existing checkpoints) : [zc, yc, xc, dz, dy, dx]
    Every consumer converts to the internal corners layout with `values_to_corners`."""
    f = os.environ.get('CT_BOX_FORMAT', 'corners').strip().lower() or 'corners'
    if f not in BOX_FORMATS:
        raise ValueError(f'CT_BOX_FORMAT must be one of {BOX_FORMATS}, got {f!r}')
    return f


def values_to_corners(v: Sequence[float], fmt: Optional[str] = None) -> List[float]:
    """6 numbers in the text layout (0-1000 or already 0-1, unchanged scale) -> [z0,z1,x0,y0,x1,y1], min/max
    ordered. 'center' extents are clamped at 0."""
    fmt = fmt or box_format()
    if fmt == 'center':
        zc, yc, xc, dz, dy, dx = (float(x) for x in v)
        dz, dy, dx = max(dz, 0.0) / 2, max(dy, 0.0) / 2, max(dx, 0.0) / 2
        return [zc - dz, zc + dz, xc - dx, yc - dy, xc + dx, yc + dy]
    z0, z1 = sorted((float(v[0]), float(v[1])))
    x0, x1 = sorted((float(v[2]), float(v[4])))
    y0, y1 = sorted((float(v[3]), float(v[5])))
    return [z0, z1, x0, y0, x1, y1]


def parse_bbox_3d(text: Optional[str]) -> List[Tuple[str, List[float]]]:
    """[(label, [z0,z1,x0,y0,x1,y1] in [0,1])] for every `{... "bbox_3d"|"bbox": [6 numbers] ...}` object in
    `text` (text layout from `box_format()`). Malformed / wrong-arity boxes are dropped; min/max are ordered and
    clamped to [0,1]."""
    out = []
    for m in _BOX_RE.finditer(text or ''):
        try:
            v = [float(x) for x in m.group(1).split(',')]
        except ValueError:
            continue
        if len(v) != 6:
            continue
        c = [min(1.0, max(0.0, x / 1000.0)) for x in values_to_corners(v)]
        lab = _LABEL_RE.search(m.group(0))
        out.append(((lab.group(1) if lab else 'x').lower(), c))
    return out


def boxes_from_messages(messages: Iterable[dict], channel: Optional[str] = None,
                        exclude_channels: Sequence[str] = DEFAULT_EXCLUDE_CHANNELS) -> torch.Tensor:
    """All GT boxes in the ASSISTANT turns of a sample, as a float (n, 6) tensor in [0, 1].
    Samples whose `channel` is in `exclude_channels` (anatomy) return an empty (0, 6) tensor."""
    if channel is not None and channel in set(exclude_channels or ()):
        return torch.zeros(0, 6)
    boxes = []
    for msg in messages or []:
        if msg.get('role') == 'assistant' and isinstance(msg.get('content'), str):
            boxes += [b for _, b in parse_bbox_3d(msg['content'])]
    return torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros(0, 6)


def boxes_from_list(values: Optional[Sequence[Sequence[float]]]) -> torch.Tensor:
    """An explicit box list `[[z0,z1,x0,y0,x1,y1], ...]` (0-1000, always the corners layout -- data fields are not
    affected by CT_BOX_FORMAT) -> float (n, 6) tensor in [0, 1], min/max ordered. Malformed entries are dropped."""
    out = []
    for v in values or []:
        try:
            v = [float(x) for x in v]
        except (TypeError, ValueError):
            continue
        if len(v) != 6:
            continue
        out.append([min(1.0, max(0.0, x / 1000.0)) for x in values_to_corners(v, 'corners')])
    return torch.tensor(out, dtype=torch.float32) if out else torch.zeros(0, 6)


def ps3_boxes_for_sample(messages: Iterable[dict], channel: Optional[str] = None,
                         exclude_channels: Sequence[str] = DEFAULT_EXCLUDE_CHANNELS,
                         explicit: Optional[Sequence[Sequence[float]]] = None) -> torch.Tensor:
    """The boxes that drive PS3 for one sample (selector focal-loss targets + GT-centred training crops).

    `explicit` (the dataset row's `ps3_boxes` field: EVERY finding of the scan) wins when present, and it overrides
    the channel exclusion. That is what lets single-target rows ("largest nodule", answer = 1 box) supervise the
    selector without marking the scan's other nodules as negatives, and get GT-centred crops on several nodules
    (so a crop's position does not reveal which one is the answer). An explicit empty list means "no findings".
    `explicit is None` (no field / a dataset without the column): the boxes parsed from the answer, as before."""
    if explicit is not None:
        return boxes_from_list(explicit)
    return boxes_from_messages(messages, channel=channel, exclude_channels=exclude_channels)


def boxes_to_token_mask(boxes: torch.Tensor, grid: Sequence[int], dilate: int = 1) -> torch.Tensor:
    """Bool (gt, gh, gw) mask of the merged tokens each box overlaps. A box smaller than a token still marks
    its containing token; every box's token range is then dilated by `dilate` tokens per side."""
    gt, gh, gw = (int(x) for x in grid)
    mask = torch.zeros(gt, gh, gw, dtype=torch.bool)
    for z0, z1, x0, y0, x1, y1 in boxes.detach().float().cpu().tolist():
        rng = []
        for a0, a1, n in ((z0, z1, gt), (y0, y1, gh), (x0, x1, gw)):
            lo = min(n - 1, int(a0 * n))
            hi = max(lo, min(n - 1, int(a1 * n - 1e-6)))       # exclusive end at an exact token boundary
            rng.append((max(0, lo - dilate), min(n, hi + 1 + dilate)))
        (za, zb), (ya, yb), (xa, xb) = rng
        mask[za:zb, ya:yb, xa:xb] = True
    return mask


def box_inside(box: Sequence[float], window: Sequence[float], tol: float = 1e-6) -> bool:
    """True if `box` lies entirely inside `window` (both [z0,z1,x0,y0,x1,y1])."""
    return (box[0] >= window[0] - tol and box[1] <= window[1] + tol and box[2] >= window[2] - tol
            and box[4] <= window[4] + tol and box[3] >= window[3] - tol and box[5] <= window[5] + tol)
