# Copyright (c) ModelScope Contributors. All rights reserved.
"""`Volume3DTemplateMixin`: adds CT-volume support to a 2D VL template.

Volumes ride the existing `<video>` channel (no new token). Compose this mixin onto a host VL
template, e.g. `class Qwen2_5_VL_CT_Template(Volume3DTemplateMixin, Qwen2_5VLTemplate): ...`.

Host-agnostic responsibilities live here: detecting + loading CT volumes into `(T, C, H, W)` tensors
(multi-channel HU windowing), batching them in the collator, and the 3D routing
(`_splice_volume_embeds`: volumes -> `model.visual_3d`, spliced into `<video>` token positions, with a
zeroed dummy forward when a batch has no volumes so the encoder stays in the autograd graph).

`_post_encode` here is the Qwen2.5-VL style (swift splices *both* image and volume features into
`inputs_embeds`). Hosts whose HF model merges vision internally (e.g. Qwen3-VL with deepstack) provide
their own `_post_encode` (splice volumes only, keep `pixel_values`). Per-token-expansion / rope lives
in each host template's `_encode`.

Set env `VISION_3D_DEBUG=1` to log, from the actual forward pass: each vision encoder's output shape
(via forward hooks) and image/video token routing per batch.
"""
import os
from typing import Any, Dict, List

import torch

from swift.utils import get_logger
from swift.utils.ct_volume_io import load_ct_volume, parse_volume_size

logger = get_logger()


class Volume3DTemplateMixin:
    # video paths with these extensions are treated as CT volumes (routed to the 3D encoder)
    volume_extensions = ('.nii', '.nii.gz', '.npy', '.npz', '.safetensors')

    # ---- volume detection & loading -------------------------------------------------------------
    def is_volume_path(self, video: Any) -> bool:
        return isinstance(video, str) and any(video.lower().endswith(ext) for ext in self.volume_extensions)

    @property
    def _variable_ct(self) -> bool:
        """True when `--ct_volume_size` is unset -> variable-resolution CT (per-volume token counts,
        capped at `vision_3d_max_tokens`). Only supported for the Qwen-VL 3D encoder (not Atlas), and
        incompatible with the Perceiver resampler (both asserted at encoder-attach time)."""
        return getattr(self, 'ct_volume_size', None) is None

    def _ct_geometry(self):
        """(patch_size, temporal_patch_size, merge_size) of the 3D ENCODER's patch grid.

        Prefer the geometry read from `--vision_3d_model`'s own config (threaded onto the template), so
        variable-resolution CT is correct for ANY Qwen vision tower even when it differs from the host
        (e.g. host Qwen3.5 patch=16 + 3D encoder Qwen2.5-VL patch=14). Falls back to the host processor's
        geometry only when the encoder geometry couldn't be read (then it must match the host)."""
        p = getattr(self, 'vision_3d_patch_size', None)
        tps = getattr(self, 'vision_3d_temporal_patch_size', None)
        m = getattr(self, 'vision_3d_merge_size', None)
        if p and tps and m:
            return int(p), int(tps), int(m)
        ip = self.processor.image_processor
        return (int(getattr(ip, 'patch_size', 16)), int(getattr(ip, 'temporal_patch_size', 2)),
                int(getattr(ip, 'merge_size', 2)))

    def _volume_token_len(self, vol: torch.Tensor) -> int:
        """Merged <video> token count a loaded (T,C,H,W) volume expands to == (T/tps)*(H/p)*(W/p)/merge^2.
        Slow-fast: the <video> placeholder carries only the FIXED fast_count (the encoder still receives the
        full volume for the slow branch -- the resize ceiling `num_volume_tokens()` is unchanged)."""
        if getattr(self, 'vision_3d_slowfast', False):
            lay = getattr(self, 'vision_3d_ps3_inline_layout', None)       # PS3 inline crops follow the fast grid
            return int(self.vision_3d_fast_count) + (lay[0] * lay[1] * lay[2] * lay[3] if lay else 0)
        p, tps, m = self._ct_geometry()
        t, _c, h, w = vol.shape
        return int((t // tps) * (h // p) * (w // p) // (m * m))

    def _init_placeholder_tokens(self):
        # The CT templates inherit a HARDCODED video_token_id from their 2D parent (Qwen2VLTemplate=151656),
        # which is WRONG for Qwen3.5 (its video token is 248057). With the mismatch, `_encode`'s
        # findall(input_ids, self.video_token_id) matches nothing -> the <video> placeholder is never
        # expanded to the encoder's token count -> only 1 visual token is spliced and the LLM never receives
        # the volume. Resolve video_token_id from the model config/processor so it ALWAYS matches the token
        # the chat template emits and the splice scatters into (model.config.video_token_id).
        super()._init_placeholder_tokens()
        vid = getattr(self.processor, 'video_token_id', None)
        if vid is None:
            cfg = getattr(getattr(self, 'model_info', None), 'config', None)
            vid = getattr(cfg, 'video_token_id', None)
        if vid is not None and int(vid) != int(getattr(self, 'video_token_id', -1)):
            from swift.utils import get_logger
            get_logger().info(f'vision_3d: video_token_id {getattr(self, "video_token_id", None)} -> {int(vid)} '
                              '(resolved from model config so <video> expansion matches the splice).')
            self.video_token_id = int(vid)

    @staticmethod
    def _volume_uid(path) -> str:
        """series_uid == basename of the volume path without extension (key into the aux label table)."""
        import os
        p = path if isinstance(path, str) else (path[0] if path else '')
        return os.path.basename(str(p)).replace('.safetensors', '')

    def _row_volume_budget(self, n_volumes: int):
        """19-Nov: with CT_SPLIT_VOLUME_BUDGET=1 a multi-scan row (report comparison: 2-3 scans) SHARES the
        vision_3d_max_tokens budget (each scan gets budget // n) instead of each scan taking the full budget --
        at 20k slow tokens with the 8/4/4 encoder one scan peaks ~55 GB, 3 scans OOM an 80 GB H100 (job 134813).
        Single-scan rows are unchanged. None = no override (default; old configs / checkpoints unchanged)."""
        import os
        if n_volumes <= 1 or os.environ.get('CT_SPLIT_VOLUME_BUDGET') != '1' or not self._variable_ct:
            return None
        return max(1, int(self.num_volume_tokens()) // int(n_volumes))

    def load_volume(self, path: str, return_native: bool = False, max_tokens=None):
        """Read a CT volume into `(T, C, H, W)` (windowing + resize; augment during training).
        Fixed mode: resize to `--ct_volume_size`. Variable mode (size unset): smart-resize to a divisible,
        `vision_3d_max_tokens`-capped target near the native shape (`--ct_inplane_tokens`: in-plane first).
        return_native (PS3): returns (vol, native_int16, stats) -- see `load_ct_volume`."""
        augment = bool(getattr(self, 'ct_augment', False)) and self.is_training
        kw = {}
        if self._variable_ct:
            p, tps, m = self._ct_geometry()
            kw = dict(patch_size=p, temporal_patch_size=tps, merge_size=m,
                      max_tokens=int(max_tokens) if max_tokens else self.num_volume_tokens(),
                      inplane_tokens=getattr(self, 'ct_inplane_tokens', None))
        if return_native:
            if augment:
                raise ValueError('--vision_3d_ps3 cannot be combined with --ct_augment (augmentation is applied to '
                                 'the low-res volume only, so native crops and GT boxes would no longer align).')
            kw['return_native'] = True
        out_dtype = {'float16': torch.float16, 'bfloat16': torch.bfloat16}.get(
            getattr(self, 'ct_load_dtype', 'float32'))  # None -> keep float32
        return load_ct_volume(
            path,
            ct_windows=self.ct_windows,
            ct_window_base=self.ct_window_base,
            volume_size=self.ct_volume_size,
            augment=augment,
            augment_prob=getattr(self, 'ct_augment_prob', 0.15),
            normalize=getattr(self, 'ct_normalize', 'none'),
            out_dtype=out_dtype,
            **kw)

    def num_volume_tokens(self) -> int:
        """LLM tokens per volume. Fixed mode: the exact per-volume count. Variable mode: the MAXIMUM
        allowed per volume (the smart-resize ceiling). Set by `--vision_3d_max_tokens`."""
        if self.vision_3d_max_tokens is None:
            raise ValueError('CT template requires `--vision_3d_max_tokens` (tokens emitted per CT volume).')
        return int(self.vision_3d_max_tokens)

    def _get_get_rope_index(self):
        """B1: when the fast grid is emitted as [Tf, m*Hf, m*Wf], position ids MUST come from the volume-aware
        rope index. attach patches the model instance; this also covers a template holding an unpatched
        model (e.g. the meta-device dummy model swift uses when `template.model` is unset)."""
        fn = super()._get_get_rope_index()
        if (getattr(self, 'vision_3d_fast_rope_3d', False) and getattr(self, 'vision_3d_slowfast', False)
                and not getattr(fn, '_volume_rope', False) and getattr(fn, '__self__', None) is not None):
            import functools
            from swift.model.vision_3d.volume_rope import volume_get_rope_index
            return functools.partial(volume_get_rope_index, fn.__self__,
                                     crop_layout=getattr(self, 'vision_3d_ps3_inline_layout', None))
        return fn

    def _load_ct_inputs(self, inputs, encoded: Dict[str, Any]) -> List[torch.Tensor]:
        """Load every `<video>` CT volume of a sample -> list of (T,C,H,W). PS3 on (`vision_3d_ps3`): also put
        per-volume `ps3_native` (int16 native HU), `ps3_stats` ((C,2) standardisation stats or None) and
        `ps3_boxes` (GT finding boxes (n,6): the row's `ps3_boxes` field when present, else parsed from the assistant
        turns) into `encoded`. Off: unchanged."""
        budget = self._row_volume_budget(len(inputs.videos))
        if not getattr(self, 'vision_3d_ps3', False):
            return [self.load_volume(v, max_tokens=budget) for v in inputs.videos]
        from swift.utils.ct_boxes import DEFAULT_EXCLUDE_CHANNELS, ps3_boxes_for_sample
        vols, natives, stats = [], [], []
        for v in inputs.videos:
            vol, native, st = self.load_volume(v, return_native=True, max_tokens=budget)
            vols.append(vol)
            natives.append(native)
            stats.append(st)
        # A row's `ps3_boxes` field (every finding of the scan) takes precedence over the answer's boxes and over
        # --vision_3d_ps3_exclude_channels; rows without it fall back to the answer's boxes (unchanged behaviour).
        explicit = (getattr(inputs, 'extra_kwargs', None) or {}).get('ps3_boxes')
        boxes = ps3_boxes_for_sample(getattr(inputs, 'messages', None), channel=getattr(inputs, 'channel', None),
                                     exclude_channels=getattr(self, 'vision_3d_ps3_exclude_channels',
                                                              DEFAULT_EXCLUDE_CHANNELS),
                                     explicit=explicit)
        encoded['ps3_native'] = natives
        encoded['ps3_stats'] = stats
        # boxes belong to the sample's first volume (CT samples carry one volume); later volumes get none
        encoded['ps3_boxes'] = [boxes] + [torch.zeros(0, 6) for _ in vols[1:]]
        return vols

    def _prepare_volumes(self, volumes):
        """Loaded (T,C,H,W) volumes -> (pixel_values_volumes, video_grid_thw, token_lens).
        Fixed: stack into one tensor + constant token count. Variable: keep a LIST (sizes differ, can't
        stack) + per-volume token counts. The synthetic grid [1,2,2N] makes rope assign exactly N positions.
        B1 (`vision_3d_fast_rope_3d`, slow-fast): emit [Tf, m*Hf, m*Wf] instead -> 3D lattice positions
        (needs the host's get_rope_index patched by attach; same N tokens)."""
        if self._variable_ct:
            token_lens = [self._volume_token_len(v) for v in volumes]
            pixel_values_volumes = list(volumes)
        else:
            n = self.num_volume_tokens()
            token_lens = [n] * len(volumes)
            pixel_values_volumes = torch.stack(volumes, dim=0)
        if getattr(self, 'vision_3d_fast_rope_3d', False) and getattr(self, 'vision_3d_slowfast', False):
            from swift.model.vision_3d.volume_rope import fast_video_grid_thw
            row = fast_video_grid_thw(self.vision_3d_fast_grid, self.processor.image_processor.merge_size)
            video_grid_thw = torch.tensor([row for _ in token_lens], dtype=torch.long)
        else:
            video_grid_thw = torch.tensor([[1, 2, 2 * n] for n in token_lens], dtype=torch.long)
        return pixel_values_volumes, video_grid_thw, token_lens

    # ---- data collation --------------------------------------------------------------------------
    def _data_collator_mm_data(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        res = super()._data_collator_mm_data(batch)
        volumes = [b['pixel_values_volumes'] for b in batch if b.get('pixel_values_volumes') is not None]
        if volumes:
            if all(torch.is_tensor(v) for v in volumes):
                # fixed mode: each item is (n_vol_i, T, C, H, W); concat -> (total_vols, T, C, H, W)
                res['pixel_values_volumes'] = torch.concat(volumes, dim=0)
            else:
                # variable mode: each item is a LIST of (T,C,H,W) (sizes differ); flatten to one list,
                # preserving sample order so it aligns with the <video> token order for masked_scatter.
                flat = []
                for v in volumes:
                    flat.extend(list(v) if isinstance(v, (list, tuple)) else [v])
                res['pixel_values_volumes'] = flat
        # Flatten per-volume series_uids in the SAME order (for the aux ML-Decoder label lookup).
        uids = [u for b in batch if b.get('volume_uids') is not None for u in b['volume_uids']]
        if uids:
            res['volume_uids'] = uids
        # PS3: per-volume native HU / stats / GT boxes, flattened in the same volume order (absent when off)
        for key in ('ps3_native', 'ps3_stats', 'ps3_boxes'):
            if any(b.get(key) is not None for b in batch):
                res[key] = [x for b in batch for x in (b.get(key) or [])]
        return res

    # ---- debug instrumentation (VISION_3D_DEBUG=1) ----------------------------------------------
    @property
    def _ct_debug(self) -> bool:
        return os.environ.get('VISION_3D_DEBUG', '0') == '1'

    @staticmethod
    def _shape_str(output) -> str:
        if torch.is_tensor(output):
            return f'tensor{tuple(output.shape)} dtype={output.dtype}'
        lhs = getattr(output, 'last_hidden_state', None)
        po = getattr(output, 'pooler_output', None)
        if lhs is not None or po is not None:
            return (f'{type(output).__name__}(last_hidden_state='
                    f'{tuple(lhs.shape) if lhs is not None else None}, '
                    f'pooler_output={tuple(po.shape) if po is not None else None})')
        if isinstance(output, (tuple, list)):
            return '[' + ', '.join(tuple(o.shape).__repr__() if torch.is_tensor(o) else type(o).__name__
                                   for o in output) + ']'
        return type(output).__name__

    def _register_debug_hooks(self, model) -> None:
        """Forward-hook `model.visual` (2D) and `model.visual_3d` (3D) to log their output shapes."""
        if getattr(self, '_ct_debug_hooked', False):
            return
        self._ct_debug_hooked = True

        def make_hook(tag):
            def hook(_module, _args, output):
                logger.info(f'[vision_3d_debug] {tag} encoder output: {self._shape_str(output)}')
            return hook

        visual = getattr(model, 'visual', None)
        if visual is not None:
            visual.register_forward_hook(make_hook('2D (model.visual)'))
        visual_3d = getattr(model, 'visual_3d', None)
        if visual_3d is not None:
            visual_3d.register_forward_hook(make_hook('3D (model.visual_3d)'))
        logger.info(f'[vision_3d_debug] registered hooks: 2D={visual is not None}, 3D={visual_3d is not None}')

    def _debug_tokens(self, inputs, model) -> None:
        input_ids = inputs['input_ids']
        img_id = getattr(model.config, 'image_token_id', getattr(self, 'image_token_id', None))
        vid_id = getattr(model.config, 'video_token_id', getattr(self, 'video_token_id', None))
        n_img = int((input_ids == img_id).sum()) if img_id is not None else -1
        n_vid = int((input_ids == vid_id).sum()) if vid_id is not None else -1
        pv = inputs.get('pixel_values')
        pvv = inputs.get('pixel_values_volumes')
        logger.info(f'[vision_3d_debug] batch input_ids={tuple(input_ids.shape)} | image_tokens={n_img} '
                    f'video_tokens={n_vid} | images_present={pv is not None} '
                    f'(pixel_values={tuple(pv.shape) if pv is not None else None}) | '
                    f'volumes_present={pvv is not None} '
                    f'(pixel_values_volumes={tuple(pvv.shape) if pvv is not None else None})')

    def _debug_start(self, model, inputs) -> None:
        if self._ct_debug:
            self._register_debug_hooks(model)
            self._debug_tokens(inputs, model)

    def _visual_2d_trainable(self, model) -> bool:
        """True if the 2D vision tower (`model.visual`) has any trainable params. Cached (requires_grad
        doesn't change mid-training). When False, the no-image dummy 2D forward is skipped entirely."""
        cached = getattr(self, '_visual2d_trainable_cache', None)
        if cached is None:
            visual = getattr(model, 'visual', None)
            cached = bool(visual is not None and any(p.requires_grad for p in visual.parameters()))
            self._visual2d_trainable_cache = cached
        return cached

    # ---- embedding-time dual routing (Qwen2.5-VL style: splice both here) ------------------------
    def _post_encode(self, model, inputs: Dict[str, Any]) -> Dict[str, Any]:
        self._debug_start(model, inputs)
        input_ids = inputs['input_ids']
        base_model = self.get_base_model(model)
        if hasattr(base_model.model, 'embed_tokens'):
            inputs_embeds = base_model.model.embed_tokens(input_ids)
        else:
            inputs_embeds = base_model.model.language_model.embed_tokens(input_ids)
        if self.is_training:
            # Training: swift owns both splices. 2D path: images -> model.visual. `_get_inputs_embeds_hf`
            # also emits a zeroed (`* 0`) dummy image for batches with NO images, purely to keep the 2D
            # tower's params in the autograd/DDP graph (avoids "param received no grad" under DDP). That
            # dummy is only needed when the 2D tower is TRAINABLE: a frozen tower has no grads to sync, so
            # for a no-image batch we skip the 2D path entirely -- otherwise, under ZeRO-3, the dummy also
            # force-gathers the whole frozen 2D tower every step for nothing (measured ~166 ms/step waste).
            has_2d_media = inputs.get('pixel_values') is not None or inputs.get('pixel_values_videos') is not None
            if has_2d_media or self._visual_2d_trainable(model):
                inputs_embeds = self._get_inputs_embeds_hf(inputs_embeds, inputs, model.visual, self.processor,
                                                           model.config)
            # 3D path: CT volumes -> model.visual_3d, spliced into <video> token positions.
            inputs_embeds = self._splice_volume_embeds(inputs_embeds, inputs, model)
            inputs_embeds = self._fast_token_dropout(inputs_embeds, input_ids, model)   # 25-Nov, off unless p>0
            self._stash_slow_tokens(model, input_ids)          # slow-fast: push slow K/V onto cross-attn layers
            self._stash_box_queries(model, inputs)             # box head: query positions + arm hidden capture
            self._stash_ground_attn(model, inputs)             # grounding attention loss: queries + arm q/k capture
            # Aux ML-Decoder grounding loss on the pre-projector tokens (stashed by the splice's encoder
            # forward); added to the LM loss by the trainer. None when the head is off / no labeled volumes.
            self._aux_mldecoder_loss = self._compute_aux_mldecoder_loss(model, inputs)
            out = {'inputs_embeds': inputs_embeds}
            pid = self._spatial_crop_position_ids(model, inputs)   # PS3 inline crops in the fast grid's RoPE frame
            if pid is not None:
                out['position_ids'] = pid
            return out
        # Inference/generation with NO CT volume: leave everything to native HF (return inputs
        # untouched) so the 2D image / text path is byte-for-byte identical to upstream ms-swift.
        if inputs.get('pixel_values_volumes') is None:
            return inputs
        # Inference/generation WITH a CT volume: splice ONLY the 3D volume here (HF has no knowledge of
        # model.visual_3d) and pass the 2D image tensors through so the HF forward still encodes images
        # with model.visual and merges them into our inputs_embeds itself -- 2D handling stays native.
        inputs_embeds = self._splice_volume_embeds(inputs_embeds, inputs, model)
        self._stash_slow_tokens(model, input_ids)              # slow-fast: push slow K/V onto cross-attn layers
        out = {'inputs_embeds': inputs_embeds}
        pid = self._spatial_crop_position_ids(model, inputs)   # PS3 inline crops in the fast grid's RoPE frame
        if pid is not None:
            out['position_ids'] = pid
        # Only forward vision kwargs the host model's forward actually accepts. Qwen2.5-VL takes
        # `second_per_grid_ts`, but other hosts that reuse this template (e.g. Qwen3.5) do not, and HF's
        # `generate` raises on unexpected model_kwargs. Filter by the base model's forward signature.
        import inspect
        try:
            # `model` is the object generate() is called on -- match what HF validates against.
            accepted = set(inspect.signature(model.forward).parameters)
        except (TypeError, ValueError):
            accepted = None
        for key in ('pixel_values', 'pixel_values_videos', 'image_grid_thw', 'video_grid_thw', 'second_per_grid_ts'):
            if inputs.get(key) is not None and (accepted is None or key in accepted):
                out[key] = inputs[key]
        return out

    def _dummy_volume(self) -> torch.Tensor:
        """A tiny zero volume matching the configured channel/size, to keep visual_3d in the graph."""
        from swift.utils.ct_windowing import num_ct_channels
        c = num_ct_channels(self.ct_windows, self.ct_window_base)
        d, h, w = parse_volume_size(self.ct_volume_size)
        return torch.zeros(1, d, c, h, w)  # (n_vol=1, T=D, C, H, W)

    def _compute_aux_mldecoder_loss(self, model, inputs: Dict[str, Any]):
        """lambda * ASL over the pre-projector encoder tokens, for volumes whose series_uid is in the aux
        label table (others masked out). Returns a scalar tensor, or None when the head is off / no
        labeled volumes this batch. The encoder tokens were stashed on the backbone by the splice's forward."""
        bb = getattr(model, 'visual_3d', None)
        head = getattr(bb, 'aux_head', None) if bb is not None else None
        if head is None or not getattr(bb, 'aux_lambda', 0):
            return None
        feats, uids, table = bb._aux_feats, inputs.get('volume_uids'), (bb.aux_table or {})
        if not feats or not uids or len(feats) != len(uids):
            return None
        # Run the head on ALL volumes so it stays in the autograd graph on EVERY rank every step (identical
        # DDP/NCCL collective sequence -- otherwise ranks with vs without labeled volumes desync -> NCCL
        # ALLREDUCE timeout/SIGABRT). ASL is applied only to labeled volumes; if none are labeled on this
        # rank, a 0-weighted term keeps the head params in the graph with a zero gradient.
        logits = head(feats)  # (n_vol, num_classes)
        keep = [i for i, u in enumerate(uids) if table.get(u) is not None]
        if keep:
            targets = torch.stack([table[uids[i]] for i in keep]).to(logits.device)
            loss = head.loss_fn(logits[keep], targets)
        else:
            loss = logits.sum() * 0.0
        return bb.aux_lambda * loss

    def _stash_slow_tokens(self, model, input_ids):
        """Slow-fast: pad the per-volume SLOW tokens (stashed on the backbone by its forward) to
        (n_vol, T_max, enc_dim) + a validity mask, and set them on the backbone (`_slow_kv_padded` /
        `_slow_mask_padded`) where the decoder-layer cross-attn hooks read them in the upcoming LLM forward.
        Cleared (identity) when off, no volumes, or the volume<->sample mapping isn't a safe 1:1."""
        bb = getattr(model, 'visual_3d', None)
        if bb is None or not getattr(bb, 'slowfast', False):
            return
        slow = getattr(bb, '_slow_tokens', None)
        B = int(input_ids.shape[0])
        if not slow or len(slow) != B:                        # no volumes / not a 1:1 mapping (e.g. multi-volume)
            if slow and len(slow) != B and getattr(self, '_ct_debug', False):
                logger.info(f'[vision_3d_debug] slow-fast: {len(slow)} volumes != batch {B}; cross-attn skipped')
            # DISTRIBUTED-SAFE: during training, still hand the cross-attn an ALL-MASKED (B,1) dummy so the
            # cross_blocks stay in the autograd graph on EVERY rank (uniform param usage -> no DeepSpeed/DDP
            # grad-sync hang when some ranks have volumes and others don't / have multi-volume samples). The
            # fully-masked attention contributes exactly 0 (nan_to_num), so the LM output is unchanged. At
            # inference we can safely skip (no backward).
            pos_on = int(getattr(bb, 'crossattn_pos_n_freq', 0) or 0) > 0
            if self.is_training:
                dev = input_ids.device
                bb._slow_kv_padded = torch.zeros(B, 1, bb.encoder_dim, device=dev, dtype=bb.dtype)
                bb._slow_mask_padded = torch.zeros(B, 1, dtype=torch.bool, device=dev)   # all False = all masked
                bb._slow_coords_padded = torch.zeros(B, 1, 3, device=dev) if pos_on else None  # keeps k/v_pos in graph
            else:
                bb._slow_kv_padded = None
                bb._slow_mask_padded = None
                bb._slow_coords_padded = None
            bb._slow_half_padded = None
            return
        cap = getattr(bb, 'slow_max_tokens', 0) or 0
        if cap and getattr(bb, 'slow_source', 'merged') == 'stage1':
            cap *= int(getattr(bb, 'slow_r', 1)) ** 2                     # 26-Nov: stage-1 slow grid is r^2 denser
        if cap:
            cap += int(getattr(bb, 'ps3_extra_tokens', 0) or 0)            # PS3 crop tokens are never truncated
        slow = [t[:cap] if (cap and t.shape[0] > cap) else t for t in slow]   # cap K/V memory (truncate)
        T_max = max(t.shape[0] for t in slow)
        D, dev, dt = slow[0].shape[1], slow[0].device, slow[0].dtype
        kv = torch.zeros(B, T_max, D, device=dev, dtype=dt)
        mask = torch.zeros(B, T_max, dtype=torch.bool, device=dev)
        for i, t in enumerate(slow):
            kv[i, :t.shape[0]] = t
            mask[i, :t.shape[0]] = True
        bb._slow_kv_padded = kv
        bb._slow_mask_padded = mask
        # B2 / box head: per-token (z,y,x) and half-extent, padded/truncated exactly like the slow tokens
        # (None when neither feature is on)
        coords, half = getattr(bb, '_slow_coords', None), getattr(bb, '_slow_half', None)
        want = int(getattr(bb, 'crossattn_pos_n_freq', 0) or 0) > 0 or getattr(bb, 'box_head', None) is not None
        if want and coords is not None and len(coords) == B:
            cp = torch.zeros(B, T_max, 3, device=dev)
            hp = torch.zeros(B, T_max, 3, device=dev)
            for i, c in enumerate(coords):
                c = c[:slow[i].shape[0]]
                cp[i, :c.shape[0]] = c.to(dev)
                if half is not None:
                    hp[i, :c.shape[0]] = half[i][:c.shape[0]].to(dev)
            bb._slow_coords_padded = cp
            bb._slow_half_padded = hp if half is not None else None
        else:
            bb._slow_coords_padded = None
            bb._slow_half_padded = None

    def _stash_box_queries(self, model, inputs):
        """Box head (`--vision_3d_box_head`): find every `"bbox_3d": [...]` the model is trained to write (label
        positions; last-N-sliced labels are re-aligned; without usable labels, the tokens after the last <video>)
        and stash [(sample, position, box)] on the backbone + arm the final-hidden capture hook. Off: no-op."""
        bb = getattr(model, 'visual_3d', None)
        if bb is None or getattr(bb, 'box_head', None) is None:
            return
        from swift.model.vision_3d.box_head import box_queries_from_ids
        ids = inputs['input_ids']
        B, L = ids.shape
        labels = inputs.get('labels')
        if labels is not None and torch.is_tensor(labels) and labels.dim() == 2 and labels.shape[0] == B \
                and labels.shape[1] <= L and not torch.is_tensor(inputs.get('logits_to_keep')):
            valid = torch.zeros(B, L, dtype=torch.bool, device=ids.device)
            valid[:, L - labels.shape[1]:] = labels.to(ids.device) != -100
        else:
            vid = getattr(model.config, 'video_token_id', getattr(self, 'video_token_id', None))
            valid = torch.zeros(B, L, dtype=torch.bool, device=ids.device)
            for b in range(B):
                v = (ids[b] == vid).nonzero().flatten() if vid is not None else ids.new_zeros(0)
                valid[b, (int(v[-1]) + 1 if v.numel() else 0):] = True
        ids_l, valid_l = ids.tolist(), valid.tolist()
        q = [(b, pos, box, grp) for b in range(B)
             for pos, box, grp in box_queries_from_ids(ids_l[b], self.tokenizer, valid_l[b], with_label=True)]
        bb._box_queries = q
        bb._box_hidden = None
        bb._box_capture_armed = bool(q)

    def _label_valid_mask(self, model, inputs):
        """(B, L) bool: positions the model is trained to write (labels, re-aligned when last-N sliced); without
        usable labels, every token after the last <video> of the sample."""
        ids = inputs['input_ids']
        B, L = ids.shape
        labels = inputs.get('labels')
        valid = torch.zeros(B, L, dtype=torch.bool, device=ids.device)
        if labels is not None and torch.is_tensor(labels) and labels.dim() == 2 and labels.shape[0] == B \
                and labels.shape[1] <= L and not torch.is_tensor(inputs.get('logits_to_keep')):
            valid[:, L - labels.shape[1]:] = labels.to(ids.device) != -100
        else:
            vid = getattr(model.config, 'video_token_id', getattr(self, 'video_token_id', None))
            for b in range(B):
                v = (ids[b] == vid).nonzero().flatten() if vid is not None else ids.new_zeros(0)
                valid[b, (int(v[-1]) + 1 if v.numel() else 0):] = True
        return valid

    def _stash_ground_attn(self, model, inputs):
        """Grounding attention loss (`--vision_3d_ground_attn_lambda` > 0; the trainer sets `bb._ga_cfg` and installs
        the q/k capture): per sample the coordinate-digit query positions, the visual token positions and which of
        them overlap each array's GT box; arms the capture for this forward. Off: no-op."""
        bb = getattr(model, 'visual_3d', None)
        cfg = getattr(bb, '_ga_cfg', None) if bb is not None else None
        cap = getattr(bb, '_ga_capture', None) if bb is not None else None
        if not cfg or cap is None:
            return
        from swift.model.vision_3d.ground_attn import stash_items
        vid = getattr(model.config, 'video_token_id', getattr(self, 'video_token_id', None))
        am = inputs.get('attention_mask')
        self._ga_step = getattr(self, '_ga_step', 0) + 1
        bb._ga_items = stash_items(bb, self.tokenizer, inputs['input_ids'], self._label_valid_mask(model, inputs), vid,
                                   am if torch.is_tensor(am) and am.dim() == 2 else None,
                                   numbers=cfg.get('numbers', 'all'), max_queries=int(cfg.get('max_queries', 64)),
                                   seed=self._ga_step, target=cfg.get('target', 'remaining'))
        if bb._ga_items:
            cap.arm()
        else:
            cap.clear()

    def _spatial_crop_position_ids(self, model, inputs):
        """`--vision_3d_ps3_inline_rope spatial`: give every inline crop token the M-RoPE position of its TRUE volume
        location in the fast grid's frame (fractional, between the fast cells it covers) instead of a fixed slot.
        Runs after the encoder (crop locations are chosen in its forward). Text positions are untouched, so the
        rope deltas used for decoding stay valid. Returns new (3, B, L) float position_ids, or None (off / nothing
        to do). Generation prefill without 3D position_ids: computes them (and the rope deltas) first."""
        bb = getattr(model, 'visual_3d', None)
        if bb is None or getattr(bb, 'ps3_inline_rope', 'slot') != 'spatial' or not getattr(bb, 'ps3_inline', False):
            return None
        crops = getattr(bb, '_ps3_crop_coords', None)
        if not crops or inputs.get('pixel_values_volumes') is None:
            return None
        from swift.model.vision_3d.ground_attn import spatial_crop_positions
        ids = inputs['input_ids']
        pid = inputs.get('position_ids')
        if pid is None or not torch.is_tensor(pid) or pid.dim() != 3:
            fn = self._get_get_rope_index()
            kw = {}
            if inputs.get('mm_token_type_ids') is not None:
                kw['mm_token_type_ids'] = inputs['mm_token_type_ids']
            am = inputs.get('attention_mask')
            pid, deltas = fn(ids, image_grid_thw=inputs.get('image_grid_thw'), video_grid_thw=inputs.get('video_grid_thw'),
                             attention_mask=am if torch.is_tensor(am) and am.dim() == 2 else None, **kw)
            owner = getattr(fn, '__self__', None) or (fn.args[0] if getattr(fn, 'args', None) else None)
            if owner is not None and hasattr(owner, 'rope_deltas'):
                owner.rope_deltas = deltas                      # decode steps continue from the prefill's text positions
        if pid.shape[0] == 4:                                   # [text, t, h, w] -> the 3 M-RoPE rows
            pid = pid[1:]
        pid = pid.to(ids.device).float().clone()
        vid = getattr(model.config, 'video_token_id', getattr(self, 'video_token_id', None))
        nf = int(bb.num_fast_tokens())
        vol, done = 0, 0
        for b in range(ids.shape[0]):
            v = (ids[b] == vid).nonzero().flatten()
            if v.numel() == 0:
                continue
            if vol < len(crops) and v.numel() == nf + crops[vol].shape[0]:
                start = pid[:, b, v[0]]
                pid[:, b, v[nf:]] = spatial_crop_positions(start, crops[vol].to(pid.device), bb.fast_grid).to(pid.dtype)
                done += 1
            vol += 1
        if not getattr(self, '_spatial_rope_logged', False) and done:
            self._spatial_rope_logged = True
            b0 = next(b for b in range(ids.shape[0]) if (ids[b] == vid).any())
            v = (ids[b0] == vid).nonzero().flatten()
            logger.info(f'vision_3d: spatial crop RoPE -> fast positions z/y/x span '
                        f'{[(float(pid[r, b0, v[:nf]].min()), float(pid[r, b0, v[:nf]].max())) for r in range(3)]}, '
                        f'crop positions {[(round(float(pid[r, b0, v[nf:]].min()), 2), round(float(pid[r, b0, v[nf:]].max()), 2)) for r in range(3)]}')
        return pid if done else None

    def _fast_token_dropout(self, inputs_embeds: torch.Tensor, input_ids: torch.Tensor, model) -> torch.Tensor:
        """Training only (`--vision_3d_fast_dropout p`): zero FAST-token embeddings in the LLM input so the answer
        has to come through the slow cross-attention (+ PS3 crops, which are left intact). Each sample's <video>
        positions are [fast (nf) | crops]; only the first nf are touched. 'sample' mode drops all nf with prob p,
        'token' mode drops each with prob p. Samples whose <video> count isn't nf / nf+crops of one volume
        (multi-volume) are skipped. Implemented as a multiply by a {0,1} mask, so every param stays in the graph
        on every rank (DDP/ZeRO-safe)."""
        bb = getattr(model, 'visual_3d', None)
        p = float(getattr(bb, 'fast_dropout', 0.0) or 0.0) if bb is not None else 0.0
        # template mode stays 'train' during the trainer's eval loop -> also require model.training, so eval losses
        # are measured WITHOUT dropout (comparable across runs).
        if p <= 0 or not self.is_training or not getattr(bb, 'slowfast', False) or not bb.training:
            return inputs_embeds
        vid = getattr(model.config, 'video_token_id', getattr(self, 'video_token_id', None))
        if vid is None:
            return inputs_embeds
        nf = int(bb.num_fast_tokens())
        crops = getattr(bb, '_ps3_crop_coords', None) or []
        mode = getattr(bb, 'fast_dropout_mode', 'sample')
        keep = torch.ones(inputs_embeds.shape[:2], device=inputs_embeds.device, dtype=inputs_embeds.dtype)
        n_drop, vol = 0, 0
        for b in range(input_ids.shape[0]):
            v = (input_ids[b] == vid).nonzero().flatten()
            if v.numel() == 0:
                continue
            n_crop = int(crops[vol].shape[0]) if vol < len(crops) and crops[vol] is not None else 0
            vol += 1
            if v.numel() not in (nf, nf + n_crop):
                continue
            fpos = v[:nf]
            if mode == 'token':
                m = torch.rand(nf, device=keep.device) < p
                keep[b, fpos[m]] = 0
                n_drop += int(m.sum())
            elif float(torch.rand(())) < p:
                keep[b, fpos] = 0
                n_drop += nf
        self._fast_dropout_last = n_drop
        if n_drop == 0:
            return inputs_embeds
        return inputs_embeds * keep.unsqueeze(-1)

    def _splice_volume_embeds(self, inputs_embeds: torch.Tensor, inputs: Dict[str, Any], model) -> torch.Tensor:
        visual_3d = getattr(model, 'visual_3d', None)
        if visual_3d is None:
            return inputs_embeds
        input_ids = inputs['input_ids']
        video_token_id = getattr(model.config, 'video_token_id', getattr(self, 'video_token_id', None))
        pixel_values_volumes = inputs.get('pixel_values_volumes')

        if pixel_values_volumes is None:
            # no volumes in this batch: dummy forward so visual_3d params receive gradient (DDP-safe)
            if self.is_training:
                # dtype is handled inside the backbone/adapter (encoder may differ from the projector)
                volume_embeds = visual_3d(self._dummy_volume().to(inputs_embeds.device))
                if self._ct_debug:
                    logger.info(f'[vision_3d_debug] no volumes -> 3D dummy forward, embeds {tuple(volume_embeds.shape)} '
                                '(added * 0, keeps visual_3d in graph)')
                inputs_embeds = inputs_embeds + volume_embeds.mean().to(inputs_embeds.device, inputs_embeds.dtype) * 0.
            return inputs_embeds

        if getattr(visual_3d, 'ps3', None) is not None:
            ps3_inputs = {k: inputs.get(f'ps3_{k}') for k in ('native', 'stats', 'boxes')}
            volume_embeds = visual_3d(pixel_values_volumes, grid=inputs.get('volume_grid_thw'), ps3_inputs=ps3_inputs)
        else:
            volume_embeds = visual_3d(pixel_values_volumes, grid=inputs.get('volume_grid_thw'))
        n_video = int((input_ids == video_token_id).sum())
        if self._ct_debug:
            logger.info(f'[vision_3d_debug] 3D real forward: pixel_values_volumes {tuple(pixel_values_volumes.shape)} '
                        f'-> projected volume_embeds {tuple(volume_embeds.shape)} scattered into {n_video} <video> tokens')
        volume_mask = (input_ids == video_token_id).unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        volume_embeds = volume_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
        inputs_embeds = inputs_embeds.masked_scatter(volume_mask, volume_embeds)
        return inputs_embeds
