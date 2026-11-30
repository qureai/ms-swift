# Copyright (c) ModelScope Contributors. All rights reserved.
import ast
import math
import os
import torch
from dataclasses import dataclass, field
from transformers.utils import is_torch_mps_available
from typing import Any, Dict, List, Literal, Optional, Union

from swift.model import MODEL_MAPPING, get_model_info_meta, get_model_name
from swift.utils import HfConfigFactory, get_dist_setting, get_logger, json_parse_to_dict

logger = get_logger()


@dataclass
class ModelArguments:
    """A dataclass that holds various arguments related to model configuration and usage.

    Args:
        model (Optional[str]): The model ID from the Hub or a local path to the model. Defaults to None.
        model_type (Optional[str]): The model type. In ms-swift, a 'model_type' groups models with the same
            architecture, loading process, and template. Defaults to None, which enables auto-selection based on
            the suffix of `--model` and the 'architectures' attribute in `config.json`. The `model_type` for a
            corresponding model can be found in the list of supported models. Note: The concept of `model_type`
            in ms-swift differs from the `model_type` in `config.json`. Custom models usually require registering
            their own `model_type` and `template`.
        model_revision (Optional[str]): The revision of the model. Defaults to None.
        task_type (str): The task type. Can be 'causal_lm', 'seq_cls', 'embedding', 'reranker', or
            'generative_reranker'. If set to 'seq_cls', you usually need to specify `--num_labels` and
            `--problem_type`. Defaults to 'causal_lm'.
        torch_dtype (Optional[str]): The data type of the model weights. Supports 'float16', 'bfloat16', 'float32'.
            Defaults to None, in which case it's read from the 'config.json' file.
        attn_impl (Optional[str]): The attention implementation to use. Options include 'sdpa', 'eager', 'flash_attn',
            'flash_attention_2', 'flash_attention_3', 'flash_attention_4', etc.
            Defaults to None, which means it will be read from 'config.json'.
            Note: Support for these implementations depends on the model's transformers implementation.
            If set to 'flash_attn' (for backward compatibility), 'flash_attention_2' will be used.
        experts_impl (Optional[str]): Expert implementation type, options are 'grouped_mm', 'batched_mm', 'eager'.
            Defaults to None. This feature requires "transformers>=5.0.0".
        new_special_tokens (List[str]): Additional special tokens to be added to the tokenizer. Can also be a path to
            a `.txt` file, where each line is a special token. Defaults to an empty list `[]`.
        num_labels (Optional[int]): The number of labels for classification tasks (when `--task_type` is 'seq_cls').
            Required for such tasks. Defaults to None.
        problem_type (Optional[str]): The problem type for classification tasks (`--task_type` 'seq_cls'). Options are
            'regression', 'single_label_classification', 'multi_label_classification'. Defaults to None, but is
            automatically set to 'regression' if the model is a reward_model or `num_labels` is 1, and
            'single_label_classification' otherwise.
        rope_scaling (Optional[str]): The RoPE scaling type. You can pass a string like 'linear', 'dynamic', or
            'yarn', and ms-swift will automatically set the corresponding `rope_scaling` and override the
            'config.json' value. Alternatively, you can pass a JSON string (e.g., '{"factor":2.0, "type":"yarn"}'),
            which will directly override the `rope_scaling` in 'config.json'. Defaults to None.
        device_map (Optional[str]): The device map configuration for the model, e.g., 'auto', 'cpu', a JSON string,
            or a path to a JSON file. This argument is passed directly to the `from_pretrained` method of transformers.
            Defaults to None, and will be set automatically based on the device and distributed training settings.
        max_memory (Optional[str]): The maximum memory allocation for each device when `device_map` is 'auto' or
            'sequential'. Example: '{0: "20GB", 1: "20GB"}'. This argument is passed directly to the `from_pretrained`
            method of transformers. Defaults to None.
        max_model_len (Optional[int]): The maximum model length. This is used to calculate the RoPE scaling factor
            when `rope_scaling` is specified as a string. If not None, it overrides the `max_position_embeddings`
            value in 'config.json'. Defaults to None.
        local_repo_path (Optional[str]): Path to a local repository for models that require a GitHub repo during
            loading (e.g., deepseek-vl2). This avoids network issues during `git clone`. Defaults to None.
        init_strategy (Optional[str]): The strategy to initialize all uninitialized parameters when loading a model
            (especially for custom architectures). Options include 'zero', 'uniform', 'normal', 'xavier_uniform',
            'xavier_normal', 'kaiming_uniform', 'kaiming_normal', 'orthogonal'. Defaults to None.
    """
    model: Optional[str] = None  # model id or model path
    model_type: Optional[str] = field(
        default=None, metadata={'help': f'model_type choices: {list(MODEL_MAPPING.keys())}'})
    model_revision: Optional[str] = None
    task_type: Literal['causal_lm', 'seq_cls', 'embedding', 'reranker', 'generative_reranker'] = None

    torch_dtype: Literal['bfloat16', 'float16', 'float32', None] = None
    # flash_attn: It will automatically convert names based on the model.
    # None: It will be automatically selected between sdpa and eager.
    # 'flash_attn', 'sdpa', 'eager', 'flex_attention',
    # 'flash_attention_2', 'flash_attention_3', 'flash_attention_4'
    attn_impl: Optional[str] = None
    experts_impl: Optional[str] = None
    new_special_tokens: List[str] = field(default_factory=list)

    num_labels: Optional[int] = None
    problem_type: Literal['regression', 'single_label_classification', 'multi_label_classification'] = None
    rope_scaling: Optional[str] = None
    device_map: Optional[Union[dict, str]] = None
    max_memory: Optional[Union[dict, str]] = None
    max_model_len: Optional[int] = None
    # When some model code needs to be downloaded from GitHub,
    # this parameter specifies the path to the locally downloaded repository.
    local_repo_path: Optional[str] = None
    init_strategy: Literal['zero', 'uniform', 'normal', 'xavier_uniform', 'xavier_normal', 'kaiming_uniform',
                           'kaiming_normal', 'orthogonal'] = None

    # ===== Optional secondary 3D vision encoder (for CT volumes) =====
    # vision_3d_model: model id/path whose vision encoder is used as a 3D backbone for CT volumes.
    #   It may be a full VLM (only its vision tower is extracted) or a dedicated 3D encoder (e.g. Pillar0/Atlas).
    #   Defaults to None -> no 3D encoder is loaded and behaviour is identical to upstream ms-swift.
    # vision_3d_trust_remote_code: pass trust_remote_code=True when loading the 3D encoder (needed for custom-code
    #   models such as YalaLab/Pillar0-ChestCT).
    # vision_3d_module_path: explicit dotted attribute path to the vision tower submodule inside the loaded model
    #   (overrides the architecture registry / class-name heuristic). E.g. 'visual' or 'model.vision_model'.
    # vision_3d_inflate_weights: when an extracted tower has a 2D Conv patch-embed, replace it with a 3D Conv and
    #   inflate the pretrained 2D weights across the new temporal axis (True) instead of re-initialising (False).
    # vision_3d_max_tokens: number of vision tokens emitted per CT volume (adaptive-pooling target). Required
    #   when training on volumes; each volume expands to this many <video> tokens.
    # vision_3d_resampler: how the encoder's token set is reduced to `vision_3d_max_tokens` tokens and mapped
    #   into the LLM space. 'none' (default) = blind mean-pool + a 2-layer MLP projector (original behaviour);
    #   'perceiver' = a learned Perceiver resampler (latent queries cross-attend to the encoder tokens) that
    #   replaces both the mean-pool and the MLP -- learns *which* tokens to keep instead of averaging.
    # vision_3d_resampler_depth / _heads: cross-attention layers / attention heads in the Perceiver resampler.
    vision_3d_model: Optional[str] = None
    vision_3d_trust_remote_code: bool = False
    vision_3d_module_path: Optional[str] = None
    vision_3d_inflate_weights: bool = True
    # vision_3d_patch_init: how the reinitialised (channel-mismatch) 3D patch embed is initialised.
    #   'random' (default): PyTorch default init -- the pretrained ViT blocks are then fed OOD features
    #     until the input layer learns (slow; encoder stays near init for a long time).
    #   'tile': warm-start the new CT-window channels from the pretrained filters (mean-of-source, rescaled)
    #     so the pretrained encoder is useful from step 0.
    vision_3d_patch_init: Literal['random', 'tile'] = 'random'
    # vision_3d_{patch,temporal_patch,merge}_size_override (19-Nov): re-patch the 3D encoder away from the source
    #   tower's own geometry (Qwen3.5: patch 16, temporal patch 2, spatial merge 2), e.g. 8 / 4 / 4 = finer in-plane
    #   patches + a deeper conv in z + a 4x4 merge (one merged token still covers 32x32 px; the ViT sees 4x the
    #   patches). The pretrained/trained patch kernel is RESAMPLED to the new kernel (geometry.py) and a merge that
    #   is a multiple of the source merge becomes a two-stage merger (pretrained merger per 2x2 sub-block + a new
    #   averaging-initialised stage), so a warm start keeps every trained weight. None = keep (or, on reload, the
    #   checkpoint's saved geometry).
    vision_3d_patch_size_override: Optional[int] = None
    vision_3d_temporal_patch_size_override: Optional[int] = None
    vision_3d_merge_size_override: Optional[int] = None
    vision_3d_max_tokens: Optional[int] = None
    vision_3d_resampler: Literal['none', 'perceiver'] = 'none'
    vision_3d_resampler_depth: int = 2
    vision_3d_resampler_heads: int = 8
    # vision_3d_sta: inject Spatial-Temporal Attention (temporal/z-axis self-attention) into each Qwen-VL
    # vision block. Off by default (feature is fully backwards-compatible). Qwen-VL 3D encoder only.
    # vision_3d_sta_num_temporal_heads: temporal-attention heads; None => round(spatial_heads * 0.25).
    # vision_3d_sta_window: temporal-attention locality. 0 (default) => full z attention (each slice-group
    #   attends to ALL others); k>0 => band-diagonal local attention over +/- k groups (less rank pressure).
    vision_3d_sta: bool = False
    vision_3d_sta_num_temporal_heads: Optional[int] = None
    vision_3d_sta_window: int = 0
    # --- Slow-Fast tokens (opt-in; default OFF => current behaviour exactly) ---
    # vision_3d_slowfast: master switch. FAST tokens (avg+max 3D pool to a fixed grid) ride the <video>
    #   channel; SLOW tokens (full encoder tokens) feed cross-attention into the LLM (wired in a later step).
    # vision_3d_fast_grid: "Tf,Hf,Wf" fixed fast grid => fast_count = Tf*Hf*Wf per volume.
    # vision_3d_fast_pool: 'avg' | 'max' | 'avgmax' (avgmax => proj_fast input dim = 2*enc_dim).
    # vision_3d_slow_max_tokens: cap on the slow-token count (K/V memory) for the cross-attention.
    vision_3d_slowfast: bool = False
    vision_3d_fast_grid: str = '4,8,8'
    vision_3d_fast_pool: Literal['avg', 'max', 'avgmax'] = 'avgmax'
    # None = the checkpoint's saved value on reload, else 4096. An explicitly passed value now WINS over the saved one
    # (19-Nov: the 16-Nov smoke passed 20000 but the warm checkpoint's saved 12000 silently won).
    vision_3d_slow_max_tokens: Optional[int] = None
    # 25-Nov: push the LLM onto the slow path. TRAINING ONLY (never applied at inference / not saved in the config).
    # vision_3d_fast_dropout: probability of zeroing fast tokens in the LLM input (after the splice; the encoder,
    #   PS3 crop selection and the slow K/V are untouched). mode 'sample' = drop ALL fast tokens of that sample
    #   with prob p (the model must answer from slow tokens + PS3 crops); 'token' = drop each fast token with prob p.
    vision_3d_fast_dropout: float = 0.0
    vision_3d_fast_dropout_mode: Literal['sample', 'token'] = 'sample'
    # vision_3d_crossattn_lr / _weight_decay: own optimizer group for visual_3d.cross_blocks.* (None = unchanged:
    #   cross blocks follow --vit_lr / --aligner_lr as before, with the global weight decay).
    vision_3d_crossattn_lr: Optional[float] = None
    vision_3d_crossattn_weight_decay: Optional[float] = None
    # 26-Nov: source of the SLOW (cross-attn K/V) tokens. 'merged' = the final merged tokens (old behaviour; the fast
    # grid pools the same tokens, so in-plane the two had equal resolution). 'stage1' = the two-stage merger's FIRST
    # stage (re-patched encoder only): r x the in-plane resolution, r^2 x the tokens, same feature space (stage 2 is
    # an averaging-initialised Linear over them). The K/V cap scales by r^2. None = the checkpoint's saved value,
    # else 'merged'. Saved in vision_3d_config.
    vision_3d_slow_source: Optional[str] = None
    # 26-Nov speed: run the vision tower's RoPE in bf16 instead of upcasting q/k to fp32 in every block (measured -16%
    # per ViT block fwd+bwd, outputs within 0.1%). Patches transformers' Qwen3.5/Qwen3-VL apply_rotary_pos_emb_vision.
    vision_3d_rope_bf16: bool = False
    # 26-Nov: kernel for Qwen3.5's Gated-DeltaNet (linear attention) layers. 'auto' = fla when installed, EXCEPT on Hopper
    # (sm_90) with Triton in [3.4.0, 3.7.1) and no tilelang, where fla's chunk_bwd_dqkwg is wrong (fla #640; fla raises)
    # -> torch fallback (correct, slower). 'fla' / 'torch' force one.
    linear_attn_kernel: str = 'auto'
    # vision_3d_crossattn_every_n: insert the gated cross-attention on every N-th FULL-attention decoder
    #   layer (1 => all full-attn layers). Cross-attn params train at the base --learning_rate (they live in
    #   the LLM), are zero-gated at init (identity), and are saved in the main model state_dict.
    vision_3d_crossattn_every_n: int = 2
    # --- Training recipe (anti-collapse; Phase-0 diagnostic). All default to CURRENT behaviour. ---
    # vision_3d_proj_zero_init: zero-init the projector's OUTPUT Linear (proj[-1], and proj_fast[-1]) so at
    #   step 0 no gradient flows into the encoder through the projector (the tower is protected while the
    #   projector finds a sane map). On resume the trained weights overwrite the zeros.
    # vision_3d_split_lr_groups: register the NEW adapter params (proj, proj_fast, cross_blocks) under the
    #   `aligner` optimizer group so they train at --aligner_lr (HIGH), while the pretrained encoder stays in
    #   the `vit` group at --vit_lr (LOW). Off => everything stays in the vit group (current behaviour).
    vision_3d_proj_zero_init: bool = False
    # FAST projector output init: '' (follow proj_zero_init), 'zero', 'orthogonal' (full-rank start -- avoids
    # seeding the rank-1 fast-channel collapse), or 'default' (leave framework init).
    vision_3d_proj_fast_init: str = ''
    vision_3d_split_lr_groups: bool = False
    # Auxiliary ML-Decoder multi-label head on the (pre-projector) 3D encoder tokens, trained with
    # Asymmetric Loss to force per-volume grounding (a constant feature cannot minimise it). Off by
    # default (lambda 0). lambda scales the aux loss added to the LM loss. The label table maps
    # series_uid -> present-tag indices; tags file is the ordered class list (== head num_classes).
    # Volumes whose uid is not in the table are masked out of the aux loss.
    vision_3d_aux_mldecoder_lambda: float = 0.0
    vision_3d_aux_label_table: Optional[str] = None
    vision_3d_aux_tags: Optional[str] = None
    # --- Grounding (GROUNDING_3D.md). All default OFF => current behaviour exactly. ---
    # vision_3d_fast_rope_3d (B1): give the fast <video> tokens real 3D M-RoPE positions (z, y, x) over the
    #   fast grid instead of a 1D ramp. Slow-fast only. New runs / warm-starts, not a mid-run resume.
    # vision_3d_fast_grid_override (D2): "Tf,Hf,Wf" that WINS over a warm-start checkpoint's saved fast grid
    #   (plain --vision_3d_fast_grid is overridden by the saved one). proj_fast shapes are grid-independent.
    vision_3d_fast_rope_3d: bool = False
    vision_3d_fast_grid_override: Optional[str] = None
    # vision_3d_crossattn_pos (B2): add each slow token's normalised (z, y, x) (raw + n_freq Fourier bands) to
    #   its cross-attn key and value via separate zero-initialised Linears (identity at start; old checkpoints
    #   load). Covers low-res tokens and PS3 crop tokens (global coordinates). Slow-fast only.
    vision_3d_crossattn_pos: bool = False
    vision_3d_crossattn_pos_n_freq: int = 8
    # vision_3d_ps3 (D3): PS3-style selective high-res. A selection head on the low-res tokens picks K regions
    #   per volume; native crops of them (crop = "slices,px,px" native, upsampled `zoom`x in-plane) are encoded
    #   by the same 3D encoder in the global frame and appended to the slow cross-attn K/V. Selection is
    #   supervised by finding boxes (anatomy channels excluded; see --vision_3d_ps3_exclude_channels and the
    #   trainer's --vision_3d_ps3_sel_lambda). inject_layers: comma list of vision blocks where crop queries
    #   also attend to detached low-res context ('' = no injection, phase 1). Slow-fast + Qwen-VL encoder only.
    vision_3d_ps3: bool = False
    vision_3d_ps3_k: int = 8
    vision_3d_ps3_crop: str = '16,96,96'
    vision_3d_ps3_zoom: float = 2.0
    vision_3d_ps3_inject_layers: str = ''
    vision_3d_ps3_exclude_channels: str = 'anat_loc'
    # Fraction of the K crops centred on GT boxes in TRAINING (rest: predicted + random). None = the checkpoint's
    #   saved value, else 0.5. Inference always uses predicted crops only, so a lower value narrows that gap.
    vision_3d_ps3_gt_frac: Optional[float] = None
    # Option D: also splice the K PS3 crop encodings into the LLM SEQUENCE after the fast tokens (they stay in the
    #   cross-attn K/V), so the LM itself attends to high-res tokens. +K*crop_tokens <video> tokens per volume.
    #   None = the checkpoint's saved value, else off. Requires --vision_3d_ps3.
    vision_3d_ps3_inline: Optional[bool] = None
    # Visual-embedding scale (05-Nov diagnosis: fast tokens enter the LLM at norm ~125 and crop tokens ~204 vs ~0.67
    #   for text, so the residual updates barely touch them and their gradient is ~1e-4 / ~1e-6 of text's).
    #   true = RMS-normalise the fast (and inline crop) embeddings, then a learned per-channel gain initialised to
    #   `vision_3d_embed_norm_rms` (None = the LLM's mean text-embedding RMS, measured at build time and saved).
    #   None = the checkpoint's saved value, else off.
    vision_3d_embed_norm: Optional[bool] = None
    vision_3d_embed_norm_rms: Optional[float] = None
    # Dedicated PS3 crop projector (inline crops): EMA-mean-centred crop encoder tokens -> LayerNorm -> MLP
    #   (initialised from proj_fast with the [t,t] fold) instead of proj_fast([t,t]), which collapsed every crop
    #   embedding onto one direction (pairwise cos 0.97). None = the checkpoint's saved value, else off.
    vision_3d_ps3_crop_proj: Optional[bool] = None
    # Inline crop position embedding: 'zero' = zero-init Linear added raw (original; stayed at norm ~0.2 vs content
    #   ~204); 'scaled' = Linear (default init) -> RMS norm with a gain at half the content scale, trained at
    #   --aligner_lr. 'scaled' requires --vision_3d_embed_norm. None = the checkpoint's saved value, else 'zero'.
    vision_3d_ps3_inline_pos: Optional[str] = None
    # 06-Nov: M-RoPE positions of the inline crop tokens. 'slot' = fixed slots after the fast grid (original: a crop's
    #   position says which crop it is, not where it is); 'spatial' = each crop token at its TRUE volume location in
    #   the fast grid's frame (fractional, between the fast cells it covers), so attention that finds a region in the
    #   fast grid finds the crops showing it. No parameters. None = the checkpoint's saved value, else 'slot'.
    vision_3d_ps3_inline_rope: Optional[str] = None
    # PS3 GT-centre jitter during training, as a fraction of the crop size (None = saved / PS3 default 0.25). For the
    #   two-pass zoom, pass-1 centres are off by ~ a fast cell: jitter 0.5 of a 96-px crop ~ +-0.75 of a 16x8x8 cell.
    vision_3d_ps3_jitter: Optional[float] = None
    # vision_3d_crossattn_gate_mode (Fix 1): 'tanh' = legacy zero-init tanh gate (diagnosed dead: the gate never
    #   opened in any slow-fast run); 'zero_out' = zero-init o_proj + linear (1 + gate) scale (identity at init,
    #   un-gated gradients). None = the checkpoint's saved mode, else 'tanh'.
    # vision_3d_crossattn_reinit: 'auto' re-initialises the cross-attn blocks (q/k/v fresh, o_proj/gate/k_pos/
    #   v_pos zero) when a zero_out run warm-starts from a checkpoint whose blocks were trained in tanh mode (their
    #   weights are noise-drifted); a zero_out checkpoint (resume) is never re-initialised. 'true'/'false' force it.
    vision_3d_crossattn_gate_mode: Optional[str] = None
    vision_3d_crossattn_reinit: str = 'auto'
    # vision_3d_box_head: pointer-attention box head (box_head.py). The LLM hidden state at each `"bbox_3d": [`
    #   attends over the slow (+PS3) tokens and regresses the box (L1 + GIoU + attention-on-box loss; weights in
    #   the trainer args). Inference: two-pass refine of generated boxes. Slow-fast only. Off = no modules.
    vision_3d_box_head: bool = False
    vision_3d_box_head_dim: int = 512
    vision_3d_box_head_heads: int = 8

    def _init_device_map(self):
        """Prepare device map args"""
        if self.device_map:
            self.device_map: Union[str, Dict[str, Any], None] = json_parse_to_dict(self.device_map, strict=False)
        # compat mp&ddp
        _, local_rank, _, local_world_size = get_dist_setting()
        if local_world_size > 1 and isinstance(self.device_map, dict) and local_rank > 0:
            for k, v in self.device_map.items():
                if isinstance(v, int):
                    self.device_map[k] += local_rank

    def _init_max_memory(self):
        if isinstance(self.max_memory, str):
            try:
                self.max_memory = ast.literal_eval(self.max_memory)
            except Exception:
                pass
        self.max_memory = json_parse_to_dict(self.max_memory)
        # compat mp&ddp
        _, local_rank, _, local_world_size = get_dist_setting()
        if local_world_size > 1 and isinstance(self.max_memory, dict) and local_rank > 0:
            for k in list(self.max_memory.keys()):
                if isinstance(k, int):
                    self.max_memory[k + local_rank] = self.max_memory.pop(k)

    def _init_torch_dtype(self) -> None:
        """"If torch_dtype is None, find a proper dtype by the config.json/GPU"""
        from ..sft_args import SftArguments

        self.torch_dtype: Optional[torch.dtype] = HfConfigFactory.to_torch_dtype(self.torch_dtype)
        self.torch_dtype: torch.dtype = self._init_model_info()
        # Mixed Precision Training
        if isinstance(self, SftArguments):
            self._init_mixed_precision()

    def _init_mixed_precision(self):
        if is_torch_mps_available():
            fp16, bf16 = False, False
        elif self.torch_dtype in {torch.float16, torch.float32}:
            fp16, bf16 = True, False
        elif self.torch_dtype == torch.bfloat16:
            fp16, bf16 = False, True
        else:
            raise ValueError(f'args.torch_dtype: {self.torch_dtype}')
        if self.fp16 is None:
            self.fp16 = fp16
        if self.bf16 is None:
            self.bf16 = bf16

    def _init_rope_scaling(self):
        if self.rope_scaling:
            rope_scaling: dict = json_parse_to_dict(self.rope_scaling, strict=False)
            if isinstance(rope_scaling, str):
                assert rope_scaling in ['linear', 'dynamic', 'yarn']
                rope_scaling = {'type': rope_scaling}
        else:
            rope_scaling = self.model_info.rope_scaling
            # reset the factor
            rope_scaling.pop('factor', None)

        rope_type = rope_scaling.get('rope_type', rope_scaling.get('type', 'default'))
        if 'factor' not in rope_scaling and self.max_model_len is None and rope_type == 'default':
            # fix megatron qwen2_5_vl
            self.rope_scaling = rope_scaling
            logger.info(f'Setting args.rope_scaling: {rope_scaling}')
            return

        # get origin_max_model_len
        origin_max_model_len = None
        if rope_scaling and rope_scaling.get('original_max_position_embeddings') is not None:
            origin_max_model_len = rope_scaling['original_max_position_embeddings']
        elif self.model_info.rope_scaling:
            if self.model_info.rope_scaling.get('original_max_position_embeddings') is not None:
                origin_max_model_len = self.model_info.rope_scaling['original_max_position_embeddings']
            elif self.model_info.rope_scaling.get('factor') is not None:
                origin_max_model_len = self.model_info.max_model_len // self.model_info.rope_scaling['factor']
        if origin_max_model_len is None:
            origin_max_model_len = self.model_info.max_model_len
        assert origin_max_model_len is not None, '`origin_max_model_len` from model config is not set'
        rope_scaling['original_max_position_embeddings'] = origin_max_model_len

        if 'factor' not in rope_scaling:
            assert self.max_model_len is not None, (
                'max_model_len must be set if rope_scaling does not contain a "factor"')
            rope_scaling['factor'] = max(float(math.ceil(self.max_model_len / origin_max_model_len)), 1.0)
        rope_model_len = int(origin_max_model_len * rope_scaling['factor'])
        if self.max_model_len is None:
            self.max_model_len = rope_model_len
        elif self.max_model_len > rope_model_len:
            logger.warning(f'rope config ({rope_model_len} = {rope_scaling["factor"]} * '
                           f'{origin_max_model_len}) should be bigger than max_model_len '
                           f'from command line ({self.max_model_len})')
        self.rope_scaling = rope_scaling
        logger.info(f'Setting args.rope_scaling: {rope_scaling}')
        logger.info(f'Setting args.max_model_len: {self.max_model_len}')

    def _init_model_info(self) -> torch.dtype:
        model_kwargs = self.get_model_kwargs()
        if self.tuner_backend == 'unsloth':
            model_kwargs['download_model'] = True
        self.model_info, self.model_meta = get_model_info_meta(**model_kwargs)
        self.task_type = self.model_info.task_type
        self.num_labels = self.model_info.num_labels

        self.model_dir = self.model_info.model_dir
        self.model_type = self.model_info.model_type
        if self.rope_scaling or self.model_info.rope_scaling and self.max_model_len is not None:
            self._init_rope_scaling()
        return self.model_info.torch_dtype

    def _init_new_special_tokens(self):
        if isinstance(self.new_special_tokens, str):
            self.new_special_tokens = [self.new_special_tokens]
        new_special_tokens = []
        for token in self.new_special_tokens:
            if token.endswith('.txt'):
                assert os.path.isfile(token), f'special_tokens_path: {token}'
                with open(token, 'r', encoding='utf-8') as f:
                    text = f.read()
                new_special_tokens += text.split()
            else:
                new_special_tokens.append(token)
        self.new_special_tokens = new_special_tokens

    def __post_init__(self):
        if self.model is None:
            raise ValueError(f'Please set --model <model_id_or_path>`, model: {self.model}')
        self._init_new_special_tokens()
        self.model_suffix = get_model_name(self.model)
        self._init_device_map()
        self._init_max_memory()
        self._init_torch_dtype()

    def get_model_kwargs(self):
        return {
            'model_id_or_path': self.model,
            'torch_dtype': self.torch_dtype,
            'model_type': self.model_type,
            'revision': self.model_revision,
            'use_hf': self.use_hf,
            'hub_token': self.hub_token,
            'local_repo_path': self.local_repo_path,
            'device_map': self.device_map,
            'max_memory': self.max_memory,
            'quantization_config': self.get_quantization_config(),
            'attn_impl': self.attn_impl,
            'experts_impl': self.experts_impl,
            'new_special_tokens': self.new_special_tokens,
            'rope_scaling': self.rope_scaling,
            'max_model_len': self.max_model_len,
            'task_type': self.task_type,
            'num_labels': self.num_labels,
            'problem_type': self.problem_type,
            'init_strategy': self.init_strategy,
        }
