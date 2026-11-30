# Copyright (c) ModelScope Contributors. All rights reserved.
import os
from dataclasses import dataclass, field
from typing import List, Literal, Optional

from swift.template import TEMPLATE_MAPPING, get_template_meta
from swift.utils import get_logger

logger = get_logger()


@dataclass
class TemplateArguments:
    """TemplateArguments class holds various arguments for template configuration.

    This dataclass manages settings related to how data is formatted and processed using templates, including
    tokenization, truncation, loss calculation, and special handling for multimodal and agent-based models.

    Args:
        template (Optional[str]): The dialogue template type. Defaults to None, which automatically selects the
            template corresponding to the model type. Refer to the list of supported models for mappings.
        system (Optional[str]): Custom system prompt. Can be a string or a path to a .txt file. Defaults to None,
            which uses the default system from the registered template.
            Note: The priority for the system prompt is as follows:
            1. System prompt from the dataset.
            2. The `--system` command-line argument.
            3. The `default_system` set when the template was registered.
        max_length (Optional[int]): The maximum number of tokens for a single sample after tokenization. Samples
            exceeding this length are handled according to `truncation_strategy` to prevent OOM errors. Defaults to
            None, which uses the model's maximum supported length (`max_model_len`). In PPO, GRPO, and inference
            scenarios, this argument specifies the `max_prompt_length`.
        truncation_strategy (Literal['delete', 'left', 'right', 'split']): Strategy for handling samples exceeding
            `max_length`. Options are 'delete', 'left' (truncate from the left), 'right' (truncate from the right),
            and 'split' (split into multiple samples). Defaults to 'delete'.
            Note: The 'split' strategy is only supported during pre-training (e.g., `swift/megatron pt`),
            and is incompatible with `cached_dataset`. It splits long samples to avoid wasting tokens.
            Note: For multimodal models, setting this to 'left' or 'right' preserves all image tokens, which may lead
            to OOM errors.
        max_pixels (Optional[int]): The maximum number of pixels (H*W) for an input image in a multimodal model.
            Images exceeding this limit will be scaled down to prevent OOM errors. Defaults to None, meaning no limit.
            Note: This parameter applies to all multimodal models. The model-specific `MAX_PIXELS` parameter for
            Qwen2.5-VL is separate and only applies to that model.
        agent_template (Optional[str]): The Agent template to use. This determines how the 'tools' list is converted
            into a 'system' prompt, how tool calls are extracted from the model's response during inference, and the
            format for tool call messages. Options include "react_en", "hermes", "glm4", "qwen_en", "toolbench", etc.
            Defaults to None, which auto-selects based on the model type. Refer to the Agent documentation for more
            details.
        norm_bbox (Optional[Literal['norm1000', 'none']]): Controls how bounding box coordinates (from the "bbox"
            field in the dataset) are scaled. 'norm1000' scales coordinates to a 1000x1000 grid, while 'none' performs
            no scaling. Defaults to None, which auto-selects based on the model. This handles cases where images are
            resized during training (e.g., due to `max_pixels`).
        use_chat_template (bool): Whether to use the chat template or the generation template. The generation template
            is typically used for pre-training. Defaults to True.
            Note: Defaults to False for `swift pt`, which uses the generation template. This parameter is compatible
            with multimodal models.
        padding_side (Literal['left', 'right']): The side to pad on when `batch_size >= 2` during training.
            Options are 'left' or 'right'. Defaults to 'right'. For inference with `batch_size >= 2`, padding is always
            on the left.
            Note: Defaults to 'left' for PPO and GKD.
        padding_free (bool): If True, flattens the data within a batch to avoid padding, reducing memory usage and
            speeding up training. Sequences within the batch remain causally isolated. Defaults to False. Supported for
            CPT/SFT/DPO/GRPO/KTO/GKD.
            Note: This requires `--attn_impl flash_attn` and `transformers>=4.44`. Compared to packing, padding_free
            has no preprocessing overhead, but packing offers faster training speeds and more stable memory usage.
        loss_scale (str): Loss weight configuration for training tokens. Default is `'default'`.
            loss_scale includes 3 basic strategies: 'default', 'last_round', 'all', and other strategies:
            'ignore_empty_think' and agent-specific ones: 'react', 'hermes', 'qwen', 'agentflan', 'alpha_umi', etc.
            For available options, refer to
            [loss_scale module](https://github.com/modelscope/ms-swift/blob/main/swift/loss_scale/mapping.py).
            ms-swift supports mixing basic strategies with other strategies,
            for example: `'default+ignore_empty_think'`, `'last_round+ignore_empty_think'`.
            If no basic strategy is specified, it defaults to 'default',
            for example: 'hermes' is equivalent to 'default+hermes'.
            - 'default': All responses (including history) are calculated with weight 1 for cross-entropy loss
            (**system/user/multimodal tokens in messages and `tool_response` parts in Agent training are
            not included in loss calculation**). (**Default value for SFT**)
            - 'last_round': Only calculate loss for the last round response. The last round
            means all content after the last "user". (**Default value for RLHF**)
            - 'all': Calculate loss for all tokens. (**Default value for `swift pt`**)
            - 'ignore_empty_think': Ignore loss computation for empty `'<think>\n\n</think>\n\n'`
            (as long as it matches the regex `'<think>\\s*</think>\\s*'`).
            - 'react', 'hermes', 'qwen': Adjust the loss weight of the `tool_call` part to 2.
        sequence_parallel_size (int): The size of sequence parallelism. Defaults to 1. Currently supported for CPT,
            SFT, DPO, and GRPO.
        template_backend (Literal['swift', 'jinja']): The backend to use for templating. Options are 'swift' or
            'jinja'. Defaults to 'swift'. If 'jinja' is used, it will leverage `transformers.apply_chat_template`.
            Note: The 'jinja' backend is only supported for inference, not for training, as it cannot determine the
            token range for loss calculation.
        response_prefix (Optional[str]): A prefix string for the response, e.g., '<think>\\n' for Qwen-32B. This
            parameter only affects inference. Defaults to None, which is auto-set based on the model.
        enable_thinking (Optional[bool]): This parameter takes effect during inference,
            indicating whether to enable thinking mode. Default is None, the default value is determined by the
            template (model) type (True for thinking/hybrid thinking templates, False for non-thinking templates).
            If enable_thinking is False, a non-thinking prefix is added, for example the Qwen3-8B hybrid thinking
            model adds the prefix `'<think>\n\n</think>\n\n'`, while Qwen3-8B-Thinking does not add a prefix.
            If enable_thinking is True, a thinking prefix is added, for example `'<think>\n'`.
            Note: The priority of this parameter is lower than the response_prefix parameter.
        preserve_thinking (Optional[bool]): Whether to preserve historical thinking content during inference and
            training. When set to `True`, thinking content from all rounds is retained. When set to `False`,
            only the thinking content from the last round is retained (i.e., the content following the last
            user message). Defaults to `None`.
            Default behavior: For thinking models (thinking/hybrid-thinking) or when `enable_thinking` is
            explicitly enabled, this is set to `False` by default during inference and training, retaining
            only the last round of thinking content. If the `loss_scale` base strategy during training is
            not `'last_round'` (e.g., `'default'`), it defaults to `True`, and historical thinking content will
            not be removed.
        add_non_thinking_prefix (bool): This parameter only takes effect during training, indicating whether to
            add a non-thinking prefix to data samples whose assistant part does not start with the thinking
            marker `'<think>'` (typically hybrid thinking models contain a non-thinking prefix).
            This feature allows swift's built-in datasets to train hybrid thinking models. Default value is True.
            For example: the non-thinking prefix for the Qwen3-8B hybrid thinking model is
            `'<think>\n\n</think>\n\n'`, while the non-thinking prefix for Qwen3-8B-Thinking/Instruct is `''`.
            Note: During training, if the basic strategy of loss_scale is last_round, this modification is only
            applied to the last round; otherwise, for example 'default' or 'all', this modification is applied to
            every round of data. If set to False, no non-thinking prefix is added to data samples.


    """
    template: Optional[str] = field(
        default=None, metadata={'help': f'template choices: {list(TEMPLATE_MAPPING.keys())}'})
    system: Optional[str] = None  # Override the default_system in the template.
    max_length: Optional[int] = None

    truncation_strategy: Literal['delete', 'left', 'right', 'split', None] = None
    max_pixels: Optional[int] = None
    agent_template: Optional[str] = None
    norm_bbox: Literal['norm1000', 'none', None] = None
    use_chat_template: Optional[bool] = None
    padding_side: Literal['left', 'right'] = 'right'
    # train
    padding_free: bool = False
    loss_scale: str = 'default'
    sequence_parallel_size: int = 1
    # infer/deploy
    template_backend: Literal['swift', 'jinja'] = 'swift'
    # thinking
    response_prefix: Optional[str] = None
    enable_thinking: Optional[bool] = None
    preserve_thinking: Optional[bool] = None
    add_non_thinking_prefix: bool = True
    # ===== CT volume (3D encoder) data options =====
    # ct_windows: extra anatomical HU windows to add as channels (e.g. ['lung', 'mediastinum', 'bone']).
    # ct_window_base: base channel prepended to ct_windows ('full_range' == [-1000, 1000], 'minmax', or 'none').
    # ct_volume_size: 'D,H,W' resize target for CT volumes; None -> CT template default.
    # The resulting channel count (== len(base) + len(ct_windows)) must equal the 3D encoder's in_channels;
    # it is exposed as `ct_num_channels` for the encoder-attachment step.
    ct_windows: List[str] = field(default_factory=list)
    ct_window_base: Literal['full_range', 'minmax', 'none'] = 'full_range'
    ct_volume_size: Optional[str] = None
    # Photon-style probabilistic volume augmentation (training only).
    ct_augment: bool = False
    ct_augment_prob: float = 0.15
    # dtype of the LOADED CT volume tensor (host RAM / H2D). float32 (default) = current behavior; float16 /
    # bfloat16 halve host RAM + transfer (the encoder downcasts to its compute dtype anyway). All volume math
    # stays float32; only the stored result is cast.
    ct_load_dtype: Literal['float32', 'float16', 'bfloat16'] = 'float32'
    # ct_normalize: how the windowed CT channels are scaled before the 3D encoder.
    #   'none'        -> keep windowing's [0,1] range (legacy; mismatches the tower's expected input stats).
    #   'standardize' -> per-channel zero-mean/unit-std, matching what the pretrained vision tower expects
    #                    (fixes the bias-dominated, input-independent patch-embed -> required for grounding).
    ct_normalize: Literal['none', 'standardize'] = 'none'
    # ct_inplane_tokens (D1, GROUNDING_3D.md): variable-resolution resize policy. None (default) -> isotropic
    #   shrink of all axes to fit vision_3d_max_tokens (current behaviour). N -> in-plane first: the longer
    #   in-plane side keeps up to N merged tokens (N*32 px at patch 16, merge 2; never upsampled), z gets the
    #   rest of the budget. e.g. 16 -> 512 px in-plane, 46 slabs at 12k tokens.
    ct_inplane_tokens: Optional[int] = None

    def __post_init__(self):
        if getattr(self, 'model_meta', None) is not None:
            self.template_meta = get_template_meta(self.model_info, self.model_meta, template_type=self.template)
            self.template = self.template_meta.template_type
        if self.use_chat_template is None:
            self.use_chat_template = True
        if self.system is not None:
            if self.system.endswith('.txt'):
                assert os.path.isfile(self.system), f'self.system: {self.system}'
                with open(self.system, 'r', encoding='utf-8') as f:
                    self.system = f.read()
            else:
                self.system = self.system.replace('\\n', '\n')
        if self.response_prefix is not None:
            self.response_prefix = self.response_prefix.replace('\\n', '\n')
        if self.truncation_strategy is None:
            self.truncation_strategy = 'delete'
        # number of CT windowing channels; the 3D encoder's in_channels is set to match this.
        from swift.utils.ct_windowing import num_ct_channels
        self.ct_num_channels = num_ct_channels(self.ct_windows, self.ct_window_base)

    def _ps3_inline_layout(self, patch=None, tps=None, merge=None):
        """'K,t,h,w' crop-token lattice of PS3 inline crops for the template (None when off); must equal
        Vision3DBackbone.ps3_inline_layout (same k/crop/zoom and encoder geometry)."""
        if not (getattr(self, 'vision_3d_ps3', False) and getattr(self, 'vision_3d_ps3_inline', None)):
            return None
        if not (patch and tps and merge):
            patch, tps, merge = self._vision_3d_geometry()
        crop = [int(x) for x in str(getattr(self, 'vision_3d_ps3_crop', '16,96,96')).split(',')]
        zoom = float(getattr(self, 'vision_3d_ps3_zoom', 2.0))
        k = int(getattr(self, 'vision_3d_ps3_k', 8))
        u = int(patch) * int(merge)
        return f'{k},{crop[0] // int(tps)},{int(round(crop[1] * zoom)) // u},{int(round(crop[2] * zoom)) // u}'

    def _vision_3d_geometry(self):
        """(patch_size, temporal_patch_size, merge_size) of the 3D encoder (`--vision_3d_model`), read from
        ITS OWN config -- so variable-resolution CT works with ANY Qwen vision tower, not only one that
        happens to share the host model's patch grid. Returns (None, None, None) if unavailable, in which
        case the template falls back to the host processor's geometry."""
        model = getattr(self, 'vision_3d_model', None)
        if not model:
            return (None, None, None)
        try:
            from transformers import AutoConfig
            cfg = AutoConfig.from_pretrained(
                model, trust_remote_code=bool(getattr(self, 'vision_3d_trust_remote_code', False)))
            vc = getattr(cfg, 'vision_config', None) or cfg
            p = getattr(vc, 'patch_size', None)
            tps = getattr(vc, 'temporal_patch_size', None)
            m = getattr(vc, 'spatial_merge_size', None) or getattr(vc, 'merge_size', None)
            # 19-Nov re-patched encoder: the override args (or a reloaded checkpoint's saved geometry, restored
            # into them by _recover_vision_3d_args) win over the source tower's own config.
            p = getattr(self, 'vision_3d_patch_size_override', None) or p
            tps = getattr(self, 'vision_3d_temporal_patch_size_override', None) or tps
            m = getattr(self, 'vision_3d_merge_size_override', None) or m
            return (int(p) if p else None, int(tps) if tps else None, int(m) if m else None)
        except Exception as e:  # noqa
            from swift.utils import get_logger
            get_logger().warning(
                f'vision_3d: could not read patch geometry from --vision_3d_model={model} ({e}); '
                'variable-resolution CT will fall back to the host processor geometry.')
            return (None, None, None)

    def get_template_kwargs(self):
        truncation_strategy = self.truncation_strategy
        if truncation_strategy == 'delete':
            truncation_strategy = 'raise'
        # 3D-encoder patch geometry for variable-resolution CT (only needed when --ct_volume_size is unset).
        v3d_patch = v3d_tps = v3d_merge = None
        if self.ct_volume_size is None and getattr(self, 'vision_3d_model', None):
            v3d_patch, v3d_tps, v3d_merge = self._vision_3d_geometry()
        return {
            'template_type': self.template,
            'default_system': self.system,
            'max_length': self.max_length,
            'truncation_strategy': truncation_strategy,
            'max_pixels': self.max_pixels,
            'agent_template': self.agent_template,
            'norm_bbox': self.norm_bbox,
            'use_chat_template': self.use_chat_template,
            'remove_unused_columns': self.remove_unused_columns,  # from DataArguments
            'padding_side': self.padding_side,
            # train
            'padding_free': self.padding_free,
            'loss_scale': self.loss_scale,
            'sequence_parallel_size': self.sequence_parallel_size,
            # infer/deploy
            'template_backend': self.template_backend,
            # thinking
            'response_prefix': self.response_prefix,
            'enable_thinking': self.enable_thinking,
            'preserve_thinking': self.preserve_thinking,
            'add_non_thinking_prefix': self.add_non_thinking_prefix,
            # CT volume (3D encoder) data options
            'ct_windows': self.ct_windows,
            'ct_window_base': self.ct_window_base,
            'ct_volume_size': self.ct_volume_size,
            'ct_augment': self.ct_augment,
            'ct_augment_prob': self.ct_augment_prob,
            'ct_load_dtype': self.ct_load_dtype,
            'ct_normalize': self.ct_normalize,
            # from ModelArguments (present on BaseArguments); how many tokens each CT volume expands to
            'vision_3d_max_tokens': getattr(self, 'vision_3d_max_tokens', None),
            # slow-fast: <video> expands to fast_count (=prod(fast_grid)) instead of the native token count
            'vision_3d_slowfast': getattr(self, 'vision_3d_slowfast', False),
            'vision_3d_fast_grid': (getattr(self, 'vision_3d_fast_grid_override', None)
                                    or getattr(self, 'vision_3d_fast_grid', '4,8,8')),
            # GROUNDING_3D.md: B1 grid emission, D1 resize policy, D3 native-HU + GT-box loading
            'vision_3d_fast_rope_3d': getattr(self, 'vision_3d_fast_rope_3d', False),
            'ct_inplane_tokens': self.ct_inplane_tokens,
            'vision_3d_ps3': getattr(self, 'vision_3d_ps3', False),
            'vision_3d_ps3_exclude_channels': getattr(self, 'vision_3d_ps3_exclude_channels', 'anat_loc'),
            'vision_3d_ps3_inline_layout': self._ps3_inline_layout(v3d_patch, v3d_tps, v3d_merge),
            # 3D-encoder patch geometry (from --vision_3d_model's config) for variable-resolution CT
            'vision_3d_patch_size': v3d_patch,
            'vision_3d_temporal_patch_size': v3d_tps,
            'vision_3d_merge_size': v3d_merge,
        }
