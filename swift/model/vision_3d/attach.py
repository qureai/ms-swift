# Copyright (c) ModelScope Contributors. All rights reserved.
"""Orchestration: load + extract + 3D-ify a vision encoder and attach it as `model.visual_3d`."""
from typing import Optional

import torch
import torch.nn as nn

from swift.utils import get_logger
from .backbone import Vision3DBackbone
from .conv_inflate import ensure_conv3d_patch_embed
from .loader import extract_vision_tower, load_vision_3d_source_model

logger = get_logger()

# Temporal kernel/stride used when converting a 2D patch-embed conv to 3D.
DEFAULT_TEMPORAL_PATCH_SIZE = 2


def get_llm_hidden_size(model: nn.Module) -> int:
    """Find the host LLM hidden size, looking through common nested-config layouts."""
    cfg = getattr(model, 'config', None)
    if cfg is None:
        raise ValueError('vision_3d: host model has no `config`; cannot determine LLM hidden size.')
    if getattr(cfg, 'hidden_size', None):
        return cfg.hidden_size
    for sub in ('text_config', 'llm_config', 'language_config'):
        sub_cfg = getattr(cfg, sub, None)
        if sub_cfg is not None and getattr(sub_cfg, 'hidden_size', None):
            return sub_cfg.hidden_size
    raise ValueError('vision_3d: could not determine host LLM hidden_size from model config.')


def infer_encoder_dim(tower: nn.Module) -> Optional[int]:
    """Infer the vision tower's output feature dim from common config/attribute names."""
    cfg = getattr(tower, 'config', None)
    attr_names = ('out_hidden_size', 'output_dim', 'projection_dim', 'hidden_size', 'embed_dim', 'num_features',
                  'width')
    for attr in attr_names:
        if cfg is not None and getattr(cfg, attr, None):
            return int(getattr(cfg, attr))
        val = getattr(tower, attr, None)
        if isinstance(val, int):
            return val
    return None


def resolve_fast_grid(args, saved: dict) -> tuple:
    """Fast grid (Tf, Hf, Wf). `--vision_3d_fast_grid_override` (D2) > the reloaded checkpoint's saved grid >
    `--vision_3d_fast_grid`. The override exists because a warm-start's saved grid otherwise always wins;
    proj_fast's shape does not depend on the grid, so any grid loads the same weights."""
    fg = getattr(args, 'vision_3d_fast_grid_override', None) or saved.get('fast_grid') \
        or getattr(args, 'vision_3d_fast_grid', '4,8,8')
    return tuple(int(x) for x in (fg.split(',') if isinstance(fg, str) else fg))


def grounding_config_from(args, saved: dict) -> dict:
    """GROUNDING_3D.md features as recorded in `vision_3d_config`: B1 `fast_rope_3d`, D1 `ct_inplane_tokens`,
    D3 `ps3` (dict or None). A flag passed ON wins; otherwise the reloaded checkpoint's saved value is used
    (so a trained checkpoint reloads with the features it was trained with). Defaults = all off.
    PS3: an explicitly passed `--vision_3d_ps3 true` uses the CLI k/crop/zoom/inject_layers (e.g. warm-start a
    phase-1 checkpoint into phase 2 with injection; new gates start at zero); otherwise the saved dict."""
    rope = bool(getattr(args, 'vision_3d_fast_rope_3d', False)) or bool(saved.get('fast_rope_3d'))
    inplane = getattr(args, 'ct_inplane_tokens', None) or saved.get('ct_inplane_tokens') or None
    ps3 = None
    if getattr(args, 'vision_3d_ps3', False) and not getattr(args, '_ps3_from_saved', False):
        from .ps3 import PS3Config
        ps3 = PS3Config.from_string_args(
            k=getattr(args, 'vision_3d_ps3_k', 8), crop=getattr(args, 'vision_3d_ps3_crop', '16,96,96'),
            zoom=getattr(args, 'vision_3d_ps3_zoom', 2.0),
            inject_layers=getattr(args, 'vision_3d_ps3_inject_layers', '')).to_dict()
    elif saved.get('ps3'):
        ps3 = dict(saved['ps3'])
    gt_frac = getattr(args, 'vision_3d_ps3_gt_frac', None)
    # Option D: PS3 crops also go through the LLM sequence. Explicit flag (True/False) wins, else the saved value.
    inline_flag = getattr(args, 'vision_3d_ps3_inline', None)
    if ps3 is not None:
        inline = bool(inline_flag) if inline_flag is not None else bool((saved.get('ps3') or {}).get('inline'))
        if inline:
            ps3['inline'] = True
        else:
            # 26-Nov: also drop the inline-only keys a reloaded inline checkpoint carries (crop projector / scaled
            # positions / spatial RoPE) -- otherwise `--vision_3d_ps3_inline false` on such a checkpoint trips the
            # "requires --vision_3d_ps3_inline" checks below.
            for key in ('inline', 'crop_proj', 'inline_pos', 'inline_rope'):
                ps3.pop(key, None)
    elif inline_flag:
        raise ValueError('--vision_3d_ps3_inline requires --vision_3d_ps3.')
    # 05-Nov crop fixes, kept in the ps3 dict (explicit flag > saved > off; absent keys = old checkpoints).
    saved_ps3 = saved.get('ps3') or {}
    cp_flag = getattr(args, 'vision_3d_ps3_crop_proj', None)
    pos_flag = getattr(args, 'vision_3d_ps3_inline_pos', None)
    if ps3 is not None and ps3.get('inline'):
        if bool(cp_flag) if cp_flag is not None else bool(saved_ps3.get('crop_proj')):
            ps3['crop_proj'] = True
        else:
            ps3.pop('crop_proj', None)
        pos_mode = str(pos_flag).lower() if pos_flag is not None else str(saved_ps3.get('inline_pos') or 'zero')
        if pos_mode not in ('zero', 'scaled'):
            raise ValueError(f"--vision_3d_ps3_inline_pos must be 'zero' or 'scaled', got {pos_flag!r}")
        if pos_mode == 'scaled':
            ps3['inline_pos'] = 'scaled'
        else:
            ps3.pop('inline_pos', None)
    elif cp_flag or (pos_flag is not None and str(pos_flag).lower() == 'scaled'):
        raise ValueError('--vision_3d_ps3_crop_proj / --vision_3d_ps3_inline_pos scaled require --vision_3d_ps3_inline.')
    # 06-Nov inline crop RoPE mode (explicit > saved > 'slot'); key only when 'spatial' -> old configs unchanged
    rope_flag = getattr(args, 'vision_3d_ps3_inline_rope', None)
    rope_mode = str(rope_flag).lower() if rope_flag is not None else (
        str(saved_ps3.get('inline_rope') or 'slot') if (ps3 is not None and ps3.get('inline')) else 'slot')
    if rope_mode not in ('slot', 'spatial'):
        raise ValueError(f"--vision_3d_ps3_inline_rope must be 'slot' or 'spatial', got {rope_flag!r}")
    if rope_mode == 'spatial':
        if ps3 is None or not ps3.get('inline'):
            raise ValueError('--vision_3d_ps3_inline_rope spatial requires --vision_3d_ps3_inline.')
        ps3['inline_rope'] = 'spatial'
    elif ps3 is not None:
        ps3.pop('inline_rope', None)
    if ps3 is not None:
        if gt_frac is not None:            # training-only knob: an explicit value wins, else saved, else default
            ps3['gt_frac'] = float(gt_frac)
        elif 'gt_frac' in (saved.get('ps3') or {}):
            ps3['gt_frac'] = float(saved['ps3']['gt_frac'])
        jit = getattr(args, 'vision_3d_ps3_jitter', None)
        if jit is not None:                # training-only knob, same precedence as gt_frac
            ps3['jitter'] = float(jit)
        elif 'jitter' in (saved.get('ps3') or {}):
            ps3['jitter'] = float(saved['ps3']['jitter'])
    # B2 position tags on the slow cross-attn K/V: stored as the Fourier band count (None = off).
    if getattr(args, 'vision_3d_crossattn_pos', False):
        cpos = int(getattr(args, 'vision_3d_crossattn_pos_n_freq', 8))
    else:
        cpos = saved.get('crossattn_pos') or None
    # Fix 1 cross-attn gate mode: explicit flag > saved > legacy 'tanh' (old checkpoints have no key -> tanh)
    gate_mode = getattr(args, 'vision_3d_crossattn_gate_mode', None) or saved.get('crossattn_gate_mode') or 'tanh'
    # Box head: explicit `--vision_3d_box_head true` uses the CLI dim/heads; a reloaded checkpoint its saved dict.
    box_head = None
    if getattr(args, 'vision_3d_box_head', False) and not getattr(args, '_box_head_from_saved', False):
        box_head = {'dim': int(getattr(args, 'vision_3d_box_head_dim', 512)),
                    'heads': int(getattr(args, 'vision_3d_box_head_heads', 8))}
    elif saved.get('box_head'):
        box_head = dict(saved['box_head'])
    # Visual-embedding scale fix: {'rms': target} or None. Explicit True uses --vision_3d_embed_norm_rms, else the
    # saved target, else 'auto' (resolved to the text-embedding RMS by attach and then recorded). False -> off.
    en_flag = getattr(args, 'vision_3d_embed_norm', None)
    en_rms = getattr(args, 'vision_3d_embed_norm_rms', None)
    saved_en = saved.get('embed_norm') or None
    if en_flag is None:
        embed_norm = dict(saved_en) if saved_en else None
    elif en_flag:
        embed_norm = {'rms': float(en_rms) if en_rms is not None else (saved_en or {}).get('rms', 'auto')}
    else:
        embed_norm = None
    if ps3 is not None and ps3.get('inline_pos') == 'scaled' and embed_norm is None:
        raise ValueError("--vision_3d_ps3_inline_pos scaled requires --vision_3d_embed_norm.")
    out = {'fast_rope_3d': rope, 'ct_inplane_tokens': int(inplane) if inplane else None, 'ps3': ps3,
           'crossattn_pos': cpos, 'crossattn_gate_mode': gate_mode, 'box_head': box_head}
    if embed_norm is not None:             # key only when on -> old/off configs stay byte-identical
        out['embed_norm'] = embed_norm
    return out


def _text_embedding_rms(model, default: float = 0.015) -> float:
    """Per-element RMS of the LLM's input (text) embedding table (= mean row norm / sqrt(hidden)): the scale the
    visual embeddings are normalised to by --vision_3d_embed_norm. Falls back to `default` when the table is
    partitioned (ZeRO-3) or unavailable."""
    try:
        w = model.get_input_embeddings().weight
        if w.numel() == 0:
            raise ValueError('partitioned')
        return float(w.detach().float().pow(2).mean().sqrt())
    except Exception as e:  # noqa: BLE001
        logger.warning(f'vision_3d: could not measure the text-embedding RMS ({e}); using {default}.')
        return float(default)


def _post_overlay_crop_fixes(backbone) -> None:
    """After the weight overlay: a checkpoint WITHOUT the new modules (warm start from an older run) gets
    proj_crop initialised from the (now trained) proj_fast, and -- in 'scaled' position mode -- a fresh default
    init of ps3_inline_pos instead of the old near-zero weights it would otherwise inherit."""
    keys = getattr(backbone, '_overlaid_keys', set()) or set()
    mods = []
    if backbone.proj_crop is not None and not any(k.startswith('proj_crop.') for k in keys):
        mods.append('proj_crop')
    if backbone.embed_norm_pos is not None and not any(k.startswith('embed_norm_pos.') for k in keys):
        mods.append('pos')
    if not mods:
        return
    params = [p for p in backbone.parameters() if hasattr(p, 'ds_id')]
    ctx = None
    if params:
        import deepspeed
        ctx = deepspeed.zero.GatheredParameters(params, modifier_rank=0)
        ctx.__enter__()
    try:
        if 'proj_crop' in mods:
            backbone.proj_crop.init_from(backbone.proj_fast)
            logger.info('vision_3d: proj_crop initialised from proj_fast (checkpoint had no crop projector).')
        if 'pos' in mods:
            backbone.ps3_inline_pos.reset_parameters()
            logger.info("vision_3d: ps3_inline_pos re-initialised for 'scaled' mode (checkpoint had zero-init positions).")
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)


def _maybe_reinit_cross_blocks(backbone, args, saved: dict, gate_mode: str) -> bool:
    """Fix 1: after the weight overlay, re-initialise the cross-attn blocks when warm-starting a 'zero_out' run
    from a checkpoint whose blocks were trained under the (dead) tanh gate -- their q/k/v/o are noise-drifted and,
    with the gate now a fixed ~1 scale, would inject that noise. Policy (`--vision_3d_crossattn_reinit`):
    'auto' -> only when gate_mode == 'zero_out', the checkpoint's saved mode is not 'zero_out' (absent = old =
    tanh) and cross-attn weights were actually loaded; 'true' / 'false' force it. Returns True if re-initialised."""
    blocks = getattr(backbone, 'cross_blocks', None)
    if not blocks:
        return False
    policy = str(getattr(args, 'vision_3d_crossattn_reinit', 'auto') or 'auto').lower()
    loaded = any(k.startswith('cross_blocks.') for k in getattr(backbone, '_overlaid_keys', ()))
    if policy in ('true', '1', 'yes'):
        do = True
    elif policy in ('false', '0', 'no'):
        do = False
    else:
        do = gate_mode == 'zero_out' and (saved.get('crossattn_gate_mode') or 'tanh') != 'zero_out' and loaded
    if not do:
        return False
    params = [p for p in blocks.parameters() if hasattr(p, 'ds_id')]
    if params:
        import deepspeed
        with deepspeed.zero.GatheredParameters(params, modifier_rank=0):
            for cb in blocks:
                cb.reinit_()
    else:
        for cb in blocks:
            cb.reinit_()
    logger.info(f'vision_3d: cross-attn blocks RE-INITIALISED for gate_mode={gate_mode} (policy={policy}, '
                f'checkpoint mode={saved.get("crossattn_gate_mode") or "tanh"}, loaded={loaded}).')
    return True


def _load_trained_vision_3d_weights(backbone: nn.Module, model_dir: Optional[str]) -> int:
    """Overlay trained `visual_3d.*` weights from a checkpoint dir onto a freshly-built backbone.

    When `--model` points at a checkpoint produced by this fork, its safetensors carry the trained
    `visual_3d.encoder.*` / `visual_3d.proj.*` tensors. The base VLM load drops them (unknown to the
    host architecture), so we build the backbone skeleton, then copy those trained tensors in here.
    Returns the number of tensors loaded (0 => fresh training from a base VLM, nothing to overlay).
    """
    import glob
    import os
    if not model_dir or not os.path.isdir(model_dir):
        return 0
    prefix = 'visual_3d.'
    state = {}
    shards = sorted(glob.glob(os.path.join(model_dir, '*.safetensors')))
    if shards:
        from safetensors import safe_open
        for shard in shards:
            with safe_open(shard, framework='pt') as f:
                for k in f.keys():
                    if k.startswith(prefix):
                        state[k[len(prefix):]] = f.get_tensor(k)
    else:
        for b in sorted(glob.glob(os.path.join(model_dir, 'pytorch_model*.bin'))):
            for k, v in torch.load(b, map_location='cpu').items():
                if k.startswith(prefix):
                    state[k[len(prefix):]] = v
    if not state:
        return 0
    from .geometry import adapt_state_to_geometry       # 19-Nov: old 16/2/2 checkpoint -> re-patched encoder
    state = adapt_state_to_geometry(backbone, state)
    # Under DeepSpeed ZeRO-3 the freshly-built backbone params are partitioned (numel()==0 shards),
    # so a plain load_state_dict raises a size mismatch. Gather them for the load, then let deepspeed
    # re-partition on context exit. `GatheredParameters` is a no-op for non-ZeRO-3 params.
    zero3_params = [p for p in backbone.parameters() if hasattr(p, 'ds_id')]
    if zero3_params:
        import deepspeed
        with deepspeed.zero.GatheredParameters(zero3_params, modifier_rank=0):
            missing, unexpected = backbone.load_state_dict(state, strict=False)
    else:
        missing, unexpected = backbone.load_state_dict(state, strict=False)
    backbone._overlaid_keys = set(state)
    logger.info(f'vision_3d: overlaid {len(state)} trained visual_3d tensors from checkpoint `{model_dir}` '
                f'(missing={len(missing)}, unexpected={len(unexpected)}, zero3={bool(zero3_params)}).')
    return len(state)


def _patch_vision_rope_bf16() -> None:
    """26-Nov: replace the vision-tower RoPE (which upcasts q/k to fp32 in every block) with a bf16 version in the
    Qwen3.5 / Qwen3-VL modeling modules. The attention forward looks the function up at call time, so patching the
    module attribute is enough. Numerically ~identical (measured rel. diff 1e-3 on a block's output)."""
    import importlib
    for mod_name in ('transformers.models.qwen3_5.modeling_qwen3_5', 'transformers.models.qwen3_vl.modeling_qwen3_vl'):
        try:
            M = importlib.import_module(mod_name)
        except Exception:  # noqa: BLE001
            continue
        if getattr(M, '_ct_rope_bf16', False) or not hasattr(M, 'apply_rotary_pos_emb_vision'):
            continue
        rotate_half = M.rotate_half

        def apply_rotary_pos_emb_vision(q, k, cos, sin, _rh=rotate_half):
            cos, sin = cos.unsqueeze(-2).to(q.dtype), sin.unsqueeze(-2).to(q.dtype)
            return (q * cos) + (_rh(q) * sin), (k * cos) + (_rh(k) * sin)

        M.apply_rotary_pos_emb_vision = apply_rotary_pos_emb_vision
        M._ct_rope_bf16 = True
        logger.info(f'vision_3d: vision RoPE in bf16 ({mod_name}.apply_rotary_pos_emb_vision patched).')


def select_linear_attn_kernel(model: nn.Module, mode: str = 'auto') -> Optional[str]:
    """26-Nov: pick the Qwen3.5 Gated-DeltaNet chunk kernel per GPU (see `--linear_attn_kernel`). Returns the choice
    ('fla' / 'torch') or None when the model has no such layers / fla is not installed."""
    import importlib.util
    try:
        import transformers.models.qwen3_5.modeling_qwen3_5 as M
    except Exception:  # noqa: BLE001
        return None
    gdn = [m for m in model.modules() if type(m).__name__.endswith('GatedDeltaNet')]
    if not gdn or M.chunk_gated_delta_rule is None:
        return None
    mode = str(mode or 'auto').lower()
    if mode not in ('auto', 'fla', 'torch'):
        raise ValueError(f"--linear_attn_kernel must be auto|fla|torch, got {mode!r}")
    choice = 'fla'
    reason = 'forced' if mode != 'auto' else 'fla installed'
    if mode == 'torch':
        choice = 'torch'
    elif mode == 'auto' and torch.cuda.is_available():
        from packaging import version
        import triton
        cap = torch.cuda.get_device_capability()
        tv = version.parse(triton.__version__.split('+')[0])
        if (cap[0] == 9 and version.parse('3.4.0') <= tv < version.parse('3.7.1')
                and importlib.util.find_spec('tilelang') is None):
            choice, reason = 'torch', (f'Hopper sm_{cap[0]}{cap[1]} + Triton {triton.__version__} without tilelang: fla '
                                       'chunk_bwd_dqkwg is incorrect there (fla #640)')
    fn = M.torch_chunk_gated_delta_rule if choice == 'torch' else M.chunk_gated_delta_rule
    for g in gdn:
        g.chunk_gated_delta_rule = fn
    logger.info(f'linear attention ({len(gdn)} GatedDeltaNet layers): {choice} chunk kernel ({reason}).')
    return choice


def attach_vision_3d_encoder(model: nn.Module, processor, args) -> Vision3DBackbone:
    """Load `args.vision_3d_model`'s vision encoder, make it 3D, and set it as `model.visual_3d`.

    Architecture parameters (in_channels, encoder_dim, max_tokens, temporal_patch_size, volume size)
    are taken from a `vision_3d_config` saved on `model.config` when present (i.e. reloading a trained
    2D+3D checkpoint), so the rebuilt skeleton matches the saved weights exactly; otherwise they come
    from the CLI args (fresh training). After the skeleton is built, trained `visual_3d.*` weights are
    overlaid from the checkpoint dir if present.
    """
    saved = getattr(getattr(model, 'config', None), 'vision_3d_config', None) or {}
    logger.info(f'vision_3d: attaching secondary 3D vision encoder from `{args.vision_3d_model}` '
                f'(trust_remote_code={args.vision_3d_trust_remote_code}, '
                f'from_saved_config={bool(saved)}).')

    source = load_vision_3d_source_model(
        args.vision_3d_model,
        trust_remote_code=args.vision_3d_trust_remote_code,
        torch_dtype=args.torch_dtype,
        use_hf=getattr(args, 'use_hf', None),
        hub_token=getattr(args, 'hub_token', None),
        attn_impl=getattr(args, 'attn_impl', None),   # FA2/sdpa for the 3D encoder's spatial attention
    )
    tower = extract_vision_tower(source, module_path=args.vision_3d_module_path, model_type=None)

    # Number of input channels = number of CT windowing channels (set by the template args; default 1).
    # On reload, prefer the value baked into the saved config so the patch embed matches the weights.
    in_channels = int(saved.get('in_channels') or getattr(args, 'ct_num_channels', None) or 1)
    temporal_patch_size = int(saved.get('temporal_patch_size') or DEFAULT_TEMPORAL_PATCH_SIZE)
    max_tokens = args.vision_3d_max_tokens if args.vision_3d_max_tokens is not None else saved.get('vision_3d_max_tokens')
    # variable-resolution CT: when --ct_volume_size is unset, each volume keeps its native (variable)
    # token count, capped at `max_tokens`. Only supported for the Qwen-VL 3D encoder, and incompatible
    # with the Perceiver resampler (both asserted below).
    vol_size_cfg = getattr(args, 'ct_volume_size', None) or saved.get('ct_volume_size')
    variable_tokens = vol_size_cfg is None
    # Spatial-Temporal Attention (temporal/z-axis self-attention in the vision blocks); opt-in, Qwen-VL only.
    sta_enabled = bool(getattr(args, 'vision_3d_sta', False)) or bool(saved.get('sta_enabled'))
    sta_num_temporal_heads = (getattr(args, 'vision_3d_sta_num_temporal_heads', None)
                              or saved.get('sta_num_temporal_heads'))
    sta_window = int(getattr(args, 'vision_3d_sta_window', 0) or saved.get('sta_window') or 0)
    # Slow-Fast: enabled by args OR by a reloaded checkpoint's saved config; structure must be rebuilt
    # (proj_fast) BEFORE the trained weights are overlaid on resume.
    slowfast_enabled = bool(getattr(args, 'vision_3d_slowfast', False)) or bool(saved.get('slowfast_enabled'))
    fast_grid = resolve_fast_grid(args, saved)
    grounding = grounding_config_from(args, saved)
    fast_pool = saved.get('fast_pool') or getattr(args, 'vision_3d_fast_pool', 'avgmax')
    # 19-Nov: an explicitly passed cap wins (it only bounds the slow K/V length, no weight depends on it); the saved
    # value is the fallback for reloads that don't pass it. Before, the saved value always won (16-Nov smoke: 20000
    # passed, 12000 used).
    slow_max_tokens = int(getattr(args, 'vision_3d_slow_max_tokens', None) or saved.get('slow_max_tokens') or 4096)
    crossattn_every_n = int(saved.get('crossattn_every_n') or getattr(args, 'vision_3d_crossattn_every_n', 2) or 2)
    ensure_conv3d_patch_embed(
        tower,
        in_channels=in_channels,
        temporal_patch_size=temporal_patch_size,
        inflate=args.vision_3d_inflate_weights,
        patch_init=getattr(args, 'vision_3d_patch_init', 'random'),
    )
    # 19-Nov re-patch (patch / temporal patch / merge): explicit override args win, else the checkpoint's saved
    # geometry, else the tower's own. Runs BEFORE the adapter (which reads the tower config), STA and the overlay
    # (which resamples an old checkpoint's patch kernel / renames its merger -- geometry.adapt_state_to_geometry).
    from .geometry import apply_encoder_geometry, tower_geometry
    if hasattr(tower, 'patch_embed') and hasattr(getattr(tower, 'config', None), 'spatial_merge_size'):
        apply_encoder_geometry(
            tower,
            getattr(args, 'vision_3d_patch_size_override', None) or saved.get('patch_size'),
            getattr(args, 'vision_3d_temporal_patch_size_override', None) or saved.get('temporal_patch_size'),
            getattr(args, 'vision_3d_merge_size_override', None) or saved.get('merge_size'))
        patch_size_used, temporal_patch_size, merge_size_used = tower_geometry(tower)
    else:
        patch_size_used = merge_size_used = None

    llm_hidden = get_llm_hidden_size(model)

    # Atlas towers pool to a global vector by default; use the AtlasAdapter to tap per-patch tokens.
    from .atlas import AtlasAdapter, atlas_modality, atlas_token_dim, is_atlas_tower
    from .qwen_vl import QwenVLVideoAdapter, is_qwen_vl_tower, qwen_vl_token_dim
    adapter = None
    adapter_type = None
    if is_atlas_tower(tower):
        adapter_type = 'atlas'
        if variable_tokens:
            raise ValueError(
                'vision_3d/atlas: the Atlas encoder requires a fixed --ct_volume_size (its multiscale layout '
                'is derived from a configured image_size). Variable-length CT tokens (no --ct_volume_size) '
                'are only supported for the Qwen-VL 3D encoder. Pass --ct_volume_size D,H,W.')
        adapter = AtlasAdapter(atlas_modality(tower))
        # Atlas's multiscale layout is derived from the modality's configured image_size, so it must
        # match the actual input size produced by the template (`--ct_volume_size`). Sync it here.
        vol_size = getattr(args, 'ct_volume_size', None) or saved.get('ct_volume_size')
        if vol_size:
            from swift.utils.ct_volume_io import parse_volume_size
            size = list(parse_volume_size(vol_size))
            tower.model_config['modalities'][adapter.modality]['image_size'] = size
            logger.info(f'vision_3d/atlas: set encoder image_size={size} to match --ct_volume_size '
                        '(must be large enough to yield the checkpoint\'s scale count, e.g. >=128^3).')
        else:
            logger.warning('vision_3d/atlas: --ct_volume_size not set; using the encoder\'s native image_size. '
                           'Set --ct_volume_size to control volume resolution (and keep >=128^3 for Atlas).')
        enc_dim = atlas_token_dim(tower) or infer_encoder_dim(tower) or llm_hidden
    elif is_qwen_vl_tower(tower):
        # Photon-style: drive a Qwen-VL vision tower on volumes patchified as video.
        adapter_type = 'qwen_vl'
        adapter = QwenVLVideoAdapter.from_tower(tower)
        enc_dim = qwen_vl_token_dim(tower) or infer_encoder_dim(tower) or llm_hidden
        logger.info(f'vision_3d: using QwenVLVideoAdapter (patch_size={adapter.patch_size}, '
                    f'temporal_patch_size={adapter.temporal_patch_size}, merge_size={adapter.merge_size}); '
                    f'token_dim={enc_dim}. Ensure --ct_volume_size dims are divisible: T%tps==0, H,W%(ps*merge)==0.')
    else:
        enc_dim = infer_encoder_dim(tower)
        if enc_dim is None:
            logger.warning(f'vision_3d: could not infer encoder output dim; defaulting projector input to LLM hidden '
                           f'size ({llm_hidden}).')
            enc_dim = llm_hidden
    # On reload, the saved encoder_dim wins so the projector shape matches the trained proj weights.
    enc_dim = int(saved.get('encoder_dim') or enc_dim)

    # Spatial-Temporal Attention: inject temporal (z-axis) self-attention into the Qwen-VL vision blocks.
    # Must run BEFORE _load_trained_vision_3d_weights so the temporal params exist to receive trained weights.
    if sta_enabled:
        if adapter_type != 'qwen_vl':
            raise ValueError('--vision_3d_sta (temporal attention) requires a Qwen-VL 3D encoder; got '
                             f'adapter_type={adapter_type!r}. Atlas models it natively (3D convs).')
        from .sta import install_sta
        install_sta(tower, num_temporal_heads=sta_num_temporal_heads, window=sta_window)
        sta_num_temporal_heads = getattr(tower, '_sta_num_temporal_heads', sta_num_temporal_heads)

    # Token aggregator: 'none' -> mean-pool + MLP projector (default); 'perceiver' -> learned resampler.
    # On reload the saved settings win so the rebuilt module matches the trained weights.
    resampler_type = saved.get('resampler') or getattr(args, 'vision_3d_resampler', 'none')
    resampler_depth = int(saved.get('resampler_depth') or getattr(args, 'vision_3d_resampler_depth', 2))
    resampler_heads = int(saved.get('resampler_heads') or getattr(args, 'vision_3d_resampler_heads', 8))
    if variable_tokens and resampler_type != 'none':
        raise ValueError(
            f'vision_3d: variable-length CT tokens (no --ct_volume_size) are incompatible with '
            f'--vision_3d_resampler {resampler_type} -- a resampler emits a FIXED num_latents, which '
            'contradicts per-volume variable token counts. Use --vision_3d_resampler none, or set '
            '--ct_volume_size for fixed-length tokens.')
    resampler = None
    if resampler_type == 'perceiver':
        from .resampler import PerceiverResampler
        resampler = PerceiverResampler(
            input_dim=enc_dim, output_dim=llm_hidden, num_latents=max_tokens,
            depth=resampler_depth, num_heads=resampler_heads)
        logger.info(f'vision_3d: token aggregator = PerceiverResampler (latents={max_tokens}, '
                    f'depth={resampler_depth}, heads={resampler_heads}); replaces mean-pool + MLP projector.')
    else:
        logger.info(f'vision_3d: projector {enc_dim} -> {llm_hidden} (in_channels={in_channels}, '
                    f'max_tokens={max_tokens}).')

    # D3 PS3 selective high-res (opt-in): built here, BEFORE the weight overlay, so its new params
    # (visual_3d.ps3_sel_head.*, visual_3d.ps3_injector.gates.*) exist to receive trained weights on reload.
    ps3_cfg = None
    if grounding['ps3']:
        if not slowfast_enabled or adapter_type != 'qwen_vl':
            raise ValueError('--vision_3d_ps3 requires --vision_3d_slowfast and a Qwen-VL 3D encoder.')
        from swift.utils.ct_windowing import resolve_ct_window_list
        from .ps3 import PS3Config
        g = grounding['ps3']
        ps3_cfg = PS3Config.from_string_args(k=g['k'], crop=g['crop'], zoom=g['zoom'],
                                             inject_layers=g.get('inject_layers') or (),
                                             **({'gt_frac': float(g['gt_frac'])} if 'gt_frac' in g else {}),
                                             **({'jitter': float(g['jitter'])} if 'jitter' in g else {}))
        ps3_windows = resolve_ct_window_list(list(getattr(args, 'ct_windows', None) or saved.get('ct_windows') or []),
                                             getattr(args, 'ct_window_base', None) or saved.get('ct_window_base')
                                             or 'full_range')
        if 'minmax' in ps3_windows:
            raise ValueError("--vision_3d_ps3 needs fixed HU windows; ct_window_base 'minmax' depends on the whole "
                             'volume and cannot be reproduced on a crop.')
    backbone = Vision3DBackbone(
        tower,
        encoder_dim=enc_dim,
        llm_hidden_size=llm_hidden,
        max_tokens=max_tokens,
        adapter=adapter,
        resampler=resampler,
        variable_tokens=variable_tokens,
        slowfast=slowfast_enabled,
        fast_grid=fast_grid,
        fast_pool=fast_pool,
        slow_max_tokens=slow_max_tokens,
        ps3=ps3_cfg,
        ps3_windows=ps3_windows if ps3_cfg is not None else None,
    )
    if slowfast_enabled:
        logger.info(f'vision_3d: SLOW-FAST on -> fast_grid={fast_grid} (fast_count={backbone.num_fast_tokens()}), '
                    f'fast_pool={fast_pool}, slow_max_tokens={slow_max_tokens}.')
    # 26-Nov slow K/V source: explicit flag > checkpoint's saved value > 'merged' (old behaviour). 'stage1' needs the
    # re-patched encoder's TwoStageMerger (its first stage = r x the in-plane resolution of the merged/fast grid).
    slow_source = str(getattr(args, 'vision_3d_slow_source', None) or saved.get('slow_source') or 'merged').lower()
    if slow_source not in ('merged', 'stage1'):
        raise ValueError(f"--vision_3d_slow_source must be 'merged' or 'stage1', got {slow_source!r}")
    if slow_source == 'stage1':
        from .geometry import TwoStageMerger
        mg = getattr(tower, 'merger', None)
        if not slowfast_enabled or not isinstance(mg, TwoStageMerger):
            raise ValueError('--vision_3d_slow_source stage1 needs --vision_3d_slowfast and a re-patched encoder '
                             '(merge override > the source merge, i.e. a TwoStageMerger).')
        mg.keep_stage1 = True
        backbone.slow_source, backbone.slow_r = 'stage1', int(mg.r)
        logger.info(f'vision_3d: SLOW tokens from merger STAGE 1 -> {mg.r}x the in-plane resolution of the fast/merged '
                    f'grid ({mg.r ** 2}x tokens; K/V cap {slow_max_tokens} x {mg.r ** 2}).')
    if bool(getattr(args, 'vision_3d_rope_bf16', False)):
        _patch_vision_rope_bf16()
    select_linear_attn_kernel(model, getattr(args, 'linear_attn_kernel', 'auto'))
    # 25-Nov training-only knobs (read by the template's training splice / the multimodal optimizer; NOT saved
    # into the checkpoint's vision_3d config, so inference never drops tokens).
    backbone.fast_dropout = float(getattr(args, 'vision_3d_fast_dropout', 0.0) or 0.0) if slowfast_enabled else 0.0
    backbone.fast_dropout_mode = str(getattr(args, 'vision_3d_fast_dropout_mode', 'sample') or 'sample')
    backbone.crossattn_lr = getattr(args, 'vision_3d_crossattn_lr', None)
    backbone.crossattn_weight_decay = getattr(args, 'vision_3d_crossattn_weight_decay', None)
    if backbone.fast_dropout > 0:
        logger.info(f'vision_3d: FAST-TOKEN DROPOUT p={backbone.fast_dropout} mode={backbone.fast_dropout_mode} '
                    '(training only).')
    if ps3_cfg is not None:
        logger.info(f'vision_3d: PS3 on -> K={ps3_cfg.k} crops of {ps3_cfg.crop} native at zoom {ps3_cfg.zoom} '
                    f'(+{backbone.ps3_extra_tokens} slow tokens/volume), inject_layers={ps3_cfg.inject_layers}.')
        if grounding['ps3'].get('inline'):     # built BEFORE the weight overlay so trained ps3_inline_pos reloads
            backbone.enable_ps3_inline()
            logger.info(f'vision_3d: PS3 crops INLINE in the LLM sequence -> +{backbone.ps3_inline_tokens} <video> '
                        f'tokens/volume (lattice {backbone.ps3_inline_layout}); new params ps3_inline_pos (zero-init).')
            if grounding['ps3'].get('crop_proj'):
                backbone.enable_ps3_crop_proj()
                logger.info('vision_3d: dedicated PS3 crop projector ON (mean-centred -> LayerNorm -> MLP).')
            if grounding['ps3'].get('inline_rope') == 'spatial':
                backbone.ps3_inline_rope = 'spatial'
                logger.info('vision_3d: inline crop tokens use SPATIAL M-RoPE positions (their true location in the '
                            'fast grid frame), not fixed slots.')
    # 05-Nov scale fix: built BEFORE the weight overlay so trained gains reload.
    if grounding.get('embed_norm'):
        rms = grounding['embed_norm'].get('rms', 'auto')
        if rms in (None, 'auto'):
            rms = _text_embedding_rms(model)
            grounding['embed_norm'] = {'rms': rms}          # recorded in vision_3d_config -> reload is exact
        backbone.enable_embed_norm(float(rms))
        logger.info(f'vision_3d: visual embedding scale fix ON -> fast/crop embeddings RMS-normalised to {rms:.5f} '
                    f'(text-embedding RMS; norm ~{float(rms) * llm_hidden ** 0.5:.3f}).')
        if grounding['ps3'] and grounding['ps3'].get('inline_pos') == 'scaled':
            backbone.enable_ps3_inline_pos_scaled(float(rms))
            logger.info("vision_3d: inline crop positions 'scaled' (normalised to 0.5x the content scale).")
    # B1: 3D M-RoPE for the fast <video> tokens -- patch the host's get_rope_index on the INSTANCE (collator and
    # generation prefill both call it). The template emits the matching [Tf, m*Hf, m*Wf] grid.
    if grounding['fast_rope_3d']:
        if not slowfast_enabled:
            raise ValueError('--vision_3d_fast_rope_3d requires --vision_3d_slowfast (it positions the fast grid).')
        from .volume_rope import install_volume_rope
        n_patched = install_volume_rope(model, crop_layout=backbone.ps3_inline_layout)
        if n_patched == 0 and not any(getattr(getattr(mod, 'get_rope_index', None), '_volume_rope', False)
                                      for mod in model.modules()):
            raise ValueError('--vision_3d_fast_rope_3d: no module with get_rope_index/get_vision_position_ids '
                             'found on the host model (expected Qwen3.5).')
        logger.info(f'vision_3d: fast tokens use 3D M-RoPE over fast_grid={fast_grid} ({n_patched} module(s) patched).')
    target_dtype = getattr(model, 'dtype', None) or args.torch_dtype or torch.float32
    try:
        backbone = backbone.to(device=model.device)
    except Exception:  # device_map / sharded models may not expose a single .device
        pass
    # The projector/resampler must match the LLM dtype; the encoder keeps its own (e.g. Atlas float32,
    # and its output is cast to the aggregator dtype before projecting/resampling).
    backbone.proj.to(dtype=target_dtype)
    if backbone.resampler is not None:
        backbone.resampler.to(dtype=target_dtype)
    if backbone.proj_fast is not None:
        backbone.proj_fast.to(dtype=target_dtype)
    if backbone.ps3_inline_pos is not None:
        backbone.ps3_inline_pos.to(dtype=target_dtype)
    for _m in (backbone.embed_norm_fast, backbone.embed_norm_crop, backbone.embed_norm_pos, backbone.proj_crop):
        if _m is not None:
            _m.to(device=next(backbone.proj.parameters()).device, dtype=target_dtype)
    if backbone.ps3 is not None:
        backbone.ps3_sel_head.to(device=next(backbone.proj.parameters()).device, dtype=target_dtype)
    # Recipe: zero-init the projector OUTPUT Linear so step-0 sends no gradient into the tower through the
    # projector (done BEFORE the trained-weight overlay, so a resume restores the real weights over the zeros).
    if bool(getattr(args, 'vision_3d_proj_zero_init', False)):
        # BASE/slow projector: zero-init its output so step-0 sends no gradient into the tower through proj.
        if backbone.proj is not None and isinstance(backbone.proj[-1], nn.Linear):
            nn.init.zeros_(backbone.proj[-1].weight)
            if backbone.proj[-1].bias is not None:
                nn.init.zeros_(backbone.proj[-1].bias)
        logger.info('vision_3d: base projector output Linear zero-initialised (proj[-1]).')
    # FAST projector init -- a SEPARATE knob. Zero-init was found to seed a rank-~1 fast channel (the fast
    # <video> tokens collapsed while the pre-proj encoder stayed high-rank); 'orthogonal' starts it full-rank.
    # Unset -> follow proj_zero_init (backward-compatible). Runs BEFORE the trained-weight overlay (resume-safe).
    if backbone.proj_fast is not None and isinstance(backbone.proj_fast[-1], nn.Linear):
        pf_init = str(getattr(args, 'vision_3d_proj_fast_init', '') or '').lower()
        if not pf_init:
            pf_init = 'zero' if bool(getattr(args, 'vision_3d_proj_zero_init', False)) else 'default'
        w = backbone.proj_fast[-1]
        if pf_init == 'orthogonal':
            # orthogonal_ uses QR (geqrf), which is NOT implemented for bf16 on CUDA -> init in fp32, cast back.
            with torch.no_grad():
                o = torch.empty(w.weight.shape, dtype=torch.float32, device=w.weight.device)
                nn.init.orthogonal_(o)
                w.weight.copy_(o.to(w.weight.dtype))
            if w.bias is not None:
                nn.init.zeros_(w.bias)
            logger.info('vision_3d: proj_fast[-1] ORTHOGONAL-initialised (full-rank fast channel).')
        elif pf_init == 'zero':
            nn.init.zeros_(w.weight)
            if w.bias is not None:
                nn.init.zeros_(w.bias)
            logger.info('vision_3d: proj_fast[-1] zero-initialised.')

    # Optional auxiliary ML-Decoder multi-label head on the PRE-projector encoder tokens (ASL grounding
    # objective; a constant/collapsed feature cannot minimise it). Built before the weight overlay so its
    # params exist to receive trained weights on reload. Training-only: lambda 0 => skip entirely.
    aux_lambda = float(getattr(args, 'vision_3d_aux_mldecoder_lambda', 0.0) or 0.0)
    if aux_lambda > 0:
        import pandas as pd
        from .ml_decoder import Vision3DMLDecoderHead
        tags = [t.strip() for t in open(args.vision_3d_aux_tags) if t.strip()]
        backbone.aux_head = Vision3DMLDecoderHead(enc_dim=enc_dim, num_classes=len(tags)).to(
            device=getattr(model, 'device', None) or 'cpu', dtype=target_dtype)
        backbone.aux_lambda = aux_lambda
        tdf = pd.read_parquet(args.vision_3d_aux_label_table)
        table = {}
        for uid, idxs in zip(tdf['series_uid'].tolist(), tdf['tag_idxs'].tolist()):
            vec = torch.zeros(len(tags), dtype=torch.bool)
            vec[list(idxs)] = True
            table[str(uid)] = vec
        backbone.aux_table = table
        logger.info(f'vision_3d: aux ML-Decoder head ON (num_classes={len(tags)}, lambda={aux_lambda}, '
                    f'label table {len(table)} volumes).')

    # Slow-Fast: install the gated cross-attention (SLOW branch) BEFORE the weight overlay. The cross-attn
    # modules live on the backbone (`visual_3d.cross_blocks.*`) via forward hooks on the LLM decoder layers,
    # so they are (a) covered by the `visual_3d.*` overlay below on resume, and (b) targeted by the
    # `--vit_lr`/vision_tower optimizer group -- while the decoder layers' own params are never renamed.
    sf_layer_idxs = None
    if slowfast_enabled:
        from .slowfast import install_slowfast
        sf_layer_idxs = install_slowfast(model, backbone, slow_dim=enc_dim, every_n=crossattn_every_n,
                                         pos_n_freq=grounding['crossattn_pos'] or 0,
                                         gate_mode=grounding['crossattn_gate_mode'])
        logger.info(f'vision_3d: slow-fast cross-attention installed on decoder layers {sf_layer_idxs} '
                    f'(slow_dim={enc_dim}, every_n={crossattn_every_n}, '
                    f'position tags={grounding["crossattn_pos"] or "off"}, gate_mode={grounding["crossattn_gate_mode"]}).')
    elif grounding['crossattn_pos']:
        raise ValueError('--vision_3d_crossattn_pos requires --vision_3d_slowfast (it tags the slow cross-attn K/V).')
    elif grounding['crossattn_gate_mode'] != 'tanh':
        raise ValueError('--vision_3d_crossattn_gate_mode requires --vision_3d_slowfast (it is the slow cross-attn gate).')
    # Optional box head (built BEFORE the overlay so a box-head checkpoint restores its weights).
    if grounding['box_head']:
        if not slowfast_enabled:
            raise ValueError('--vision_3d_box_head requires --vision_3d_slowfast (it attends over the slow tokens).')
        from .box_head import BoxHead, install_box_head_capture
        backbone.box_head = BoxHead(int(llm_hidden), enc_dim, dim=grounding['box_head']['dim'],
                                    heads=grounding['box_head']['heads']).to(
                                        device=next(backbone.proj.parameters()).device, dtype=target_dtype)
        if not install_box_head_capture(model, backbone):
            raise ValueError('--vision_3d_box_head: could not locate the LLM decoder layers + final norm.')
        logger.info(f'vision_3d: box head ON (dim={grounding["box_head"]["dim"]}, heads={grounding["box_head"]["heads"]}).')

    # Reloading a trained checkpoint: overlay the trained visual_3d weights on top of the skeleton (which
    # currently holds freshly-loaded pretrained-encoder + randomly-initialised projector + cross_block weights).
    _load_trained_vision_3d_weights(backbone, getattr(args, 'model_dir', None))
    if slowfast_enabled:
        _maybe_reinit_cross_blocks(backbone, args, saved, grounding['crossattn_gate_mode'])
        _post_overlay_crop_fixes(backbone)

    model.visual_3d = backbone
    # Register `visual_3d` as a vision tower on the model's arch keys so swift's `--vit_lr` optimizer
    # group targets the 3D encoder + projector (otherwise the multimodal optimizer, which builds ONLY
    # vit/aligner/llm groups from these prefixes, would leave every `visual_3d.*` param OUT of the
    # optimizer -> the encoder would silently receive no updates when vit_lr/aligner_lr is set).
    # Harmless for non-CT models (no such params). No-op unless model_meta.model_arch is present.
    try:
        arch = getattr(getattr(model, 'model_meta', None), 'model_arch', None)
        if arch is not None and getattr(arch, 'vision_tower', None) is not None:
            vt = arch.vision_tower
            vt = [vt] if isinstance(vt, str) else list(vt)
            if 'visual_3d' not in vt:
                vt.append('visual_3d')
                arch.vision_tower = vt
                logger.info(f'vision_3d: registered `visual_3d` in model_arch.vision_tower -> {vt} '
                            '(so --vit_lr targets the 3D encoder + projector).')
            # Recipe: split the NEW adapter params (proj/proj_fast/cross_blocks) into the `aligner` group so
            # they train at --aligner_lr (HIGH) while the pretrained encoder stays in the vit group at --vit_lr
            # (LOW). The vit group REJECTS aligner-prefixed params, so this is a clean disjoint 2-way split.
            if bool(getattr(args, 'vision_3d_split_lr_groups', False)):
                al = getattr(arch, 'aligner', None)
                al = ([] if al is None else ([al] if isinstance(al, str) else list(al)))
                # HIGH-LR group = the NEW params: inflated patch-embed + projector(s) + cross-attn. The
                # pretrained encoder BLOCKS (and the STA temporal attn nested in them) stay in the vit group.
                # ('visual_3d.proj' also matches 'visual_3d.proj_fast'.)
                # Fix 1 zero_out: the cross-attn writes straight into the LLM residual stream with no gate to damp
                # it, so it trains at --vit_lr (= the LLM rate), NOT the 10x aligner LR (smoke 93602 diverged).
                # PS3: the selection head / injector at the aligner LR; ps3_inline_pos (zero-init, written into the
                # LLM input embeddings like the zero_out cross-attn) stays at --vit_lr.
                hi_lr = ['visual_3d.encoder.patch_embed', 'visual_3d.proj', 'visual_3d.ps3_sel_head',
                         'visual_3d.ps3_injector', 'visual_3d.box_head']
                if grounding['crossattn_gate_mode'] == 'tanh':
                    hi_lr.insert(2, 'visual_3d.cross_blocks')
                # 05-Nov: 'scaled' crop positions are output-normalised (bounded), so they train at the aligner
                # LR; proj_crop is already covered by the 'visual_3d.proj' prefix. The embed-norm gains stay at
                # --vit_lr (they set the visual scale the LLM sees; a 10x LR would let it drift back up fast).
                if (grounding['ps3'] or {}).get('inline_pos') == 'scaled':
                    hi_lr.append('visual_3d.ps3_inline_pos')
                # 19-Nov re-patch: the NEW merger stage trains at the aligner LR (its stage1 = the trained merger
                # stays with the encoder at --vit_lr; the resampled patch embed is already under patch_embed).
                from .geometry import TwoStageMerger
                if isinstance(getattr(tower, 'merger', None), TwoStageMerger):
                    hi_lr.append('visual_3d.encoder.merger.stage2')
                for pfx in hi_lr:
                    if pfx not in al:
                        al.append(pfx)
                arch.aligner = al
                logger.info(f'vision_3d: split_lr_groups ON -> new params (patch_embed/proj/cross_blocks) under '
                            f'model_arch.aligner={al} (train at --aligner_lr); pretrained blocks stay at --vit_lr.')
    except Exception as e:  # noqa: BLE001 -- never fail attach over an LR-grouping convenience
        logger.warning(f'vision_3d: could not register visual_3d in model_arch.vision_tower ({e}); '
                       '--vit_lr will NOT apply to the 3D encoder.')
    # Record how the 3D encoder was built so the checkpoint is self-describing: this dict is written to
    # config.json by save_pretrained, and read back above (`saved`) when the checkpoint is reloaded.
    if getattr(model, 'config', None) is not None:
        model.config.vision_3d_config = {
            'vision_3d_model': args.vision_3d_model,
            'vision_3d_module_path': args.vision_3d_module_path,
            'vision_3d_trust_remote_code': bool(args.vision_3d_trust_remote_code),
            'vision_3d_inflate_weights': bool(args.vision_3d_inflate_weights),
            'vision_3d_max_tokens': max_tokens,
            'in_channels': in_channels,
            'encoder_dim': enc_dim,
            'llm_hidden_size': int(llm_hidden),
            'adapter_type': adapter_type,
            'resampler': resampler_type,
            'resampler_depth': resampler_depth,
            'resampler_heads': resampler_heads,
            'variable_tokens': variable_tokens,
            'sta_enabled': sta_enabled,
            'sta_num_temporal_heads': sta_num_temporal_heads if sta_enabled else None,
            'sta_window': sta_window if sta_enabled else None,
            'slowfast_enabled': slowfast_enabled,
            'fast_grid': list(fast_grid) if slowfast_enabled else None,
            'fast_pool': fast_pool if slowfast_enabled else None,
            'slow_max_tokens': slow_max_tokens if slowfast_enabled else None,
            'slow_source': slow_source if slowfast_enabled else None,   # 26-Nov ('merged' = old behaviour)
            'crossattn_every_n': crossattn_every_n if slowfast_enabled else None,
            'crossattn_layer_idxs': sf_layer_idxs,
            'temporal_patch_size': temporal_patch_size,
            'patch_size': patch_size_used,          # 19-Nov: encoder geometry (reload rebuilds the re-patched tower)
            'merge_size': merge_size_used,
            'ct_volume_size': getattr(args, 'ct_volume_size', None) or saved.get('ct_volume_size'),
            'ct_windows': list(getattr(args, 'ct_windows', None) or []) or saved.get('ct_windows'),
            'ct_window_base': getattr(args, 'ct_window_base', None) or saved.get('ct_window_base'),
            # GROUNDING_3D.md (all None/False when off -> old checkpoints and off-runs reload unchanged)
            **grounding,
        }
    # release any non-vision parts of the source model (e.g. a full VLM's LLM tower)
    del source
    logger.info(f'vision_3d: attached model.visual_3d = {backbone.__class__.__name__}'
                f'(encoder={backbone.encoder.__class__.__name__}).')
    return backbone
