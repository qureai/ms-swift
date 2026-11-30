# Copyright (c) ModelScope Contributors. All rights reserved.
import math
import os
import platform
from dataclasses import dataclass, field
from transformers.training_args import TrainingArguments as HfTrainingArguments
from transformers.training_args_seq2seq import Seq2SeqTrainingArguments as HfSeq2SeqTrainingArguments
from typing import List, Literal, Optional, Union

from swift.loss import loss_map
from swift.utils import get_dist_setting, get_logger, is_liger_available, is_mp, json_parse_to_dict

logger = get_logger()


@dataclass
class TrainArgumentsMixin:
    """A dataclass mixin for configuring model training parameters.

    Args:
        per_device_train_batch_size (int): The batch size per GPU/TPU core for training. Defaults to 1.
        per_device_eval_batch_size (int): The batch size per GPU/TPU core for evaluation. Defaults to 1.
        gradient_accumulation_steps (Optional[int]): The number of update steps to accumulate gradients for before
            performing an optimizer step.
        tuner_backend (Optional[str]): The backend to use for parameter-efficient fine-tuning (e.g., 'peft'). Defaults
            to None.
        gradient_checkpointing (bool): If True, use gradient checkpointing to save memory at the cost of a slower
            backward pass. Defaults to True.
        vit_gradient_checkpointing (Optional[bool]): A specific gradient checkpointing setting for the Vision
            Transformer part of the model. Defaults to None.
        gradient_checkpointing_kwargs (Optional[Union[dict, str]]): Keyword arguments for
            `torch.utils.checkpoint.checkpoint`. Defaults to None.
        logging_first_step (bool): Whether to log the first global step. Defaults to True.
        logging_steps (int): Log every `logging_steps` global steps. Defaults to 5.
        router_aux_loss_coef (float): The coefficient for the router auxiliary loss in Mixture-of-Experts models.
            Defaults to 0.0.
        enable_dft_loss (bool): Whether to enable Diversity-from-Diversity (DFD) loss.
            See https://arxiv.org/abs/2508.05629. Defaults to False.
        enable_channel_loss (bool): Whether to enable channel loss. Defaults to False.
        weight_decay (float): The weight decay to apply (if not zero) to all layers except bias and LayerNorm weights.
            Defaults to 0.1.
        adam_beta2 (float): The beta2 hyperparameter for the AdamW optimizer. Defaults to 0.95.
        lr_scheduler_type (str): The learning rate scheduler type to use. Defaults to 'cosine'.
        lr_scheduler_kwargs (Optional[Union[dict, str]]): Additional keyword arguments for the learning rate scheduler,
            passed as a JSON string or a dictionary. Defaults to None.
        report_to (List[str]): The list of integrations to report results to (e.g., 'tensorboard', 'wandb'). Defaults
            to ['tensorboard']. If you specify `--report_to wandb`, you can set the project name through `WANDB_PROJECT`
            and specify the API KEY corresponding to your account through `WANDB_API_KEY`.
        dataloader_num_workers (Optional[int]): The number of subprocesses to use for data loading. Defaults to None.
        dataloader_persistent_workers (bool): If True, the data loader workers will not be shut down after a dataset
            has been consumed once. Defaults to False.
        dataloader_prefetch_factor (Optional[int]): The number of batches loaded in advance by each worker. Defaults
            to None.
        use_liger_kernel (bool): Whether to use the Liger kernel for optimization. Defaults to False.
        check_model (bool): If True, checks local model files for corruption or modification and provides a warning.
            Should be set to False in an offline environment. Defaults to True.
        acc_strategy (Literal['token', 'seq']): The strategy for calculating accuracy during training and validation.
            Can be 'token' for token-level accuracy or 'seq' for sequence-level accuracy. Defaults to 'token'.
        train_dataloader_shuffle (bool): Whether to shuffle the training data. Defaults to True.
        group_by_length (bool): Whether to group samples with approximately the same length together in the
            training dataset (with a random factor).
        max_epochs (Optional[int]): The total number of training epochs to perform. Overrides `num_train_epochs`.
            Defaults to None.
        aligner_lr (Optional[float]): A specific learning rate for the aligner part of the model. Defaults to None.
        vit_lr (Optional[float]): A specific learning rate for the Vision Transformer part of the model. Defaults to
            None.
        use_logits_to_keep (Optional[bool]): If enabled, reduces VRAM usage and speeds up training by calculating and
            storing only the necessary logits based on the labels during the forward pass. If None, the behavior is
            automatically determined. Defaults to None.
        ds3_gather_for_generation (bool): In DeepSpeed ZeRO-3, whether to gather model parameters for generation.
            Defaults to True.
        resume_only_model (bool): When resuming from a checkpoint, whether to load only the model weights and not the
            optimizer/scheduler states. Defaults to False.

        optimizer (Optional[str]):The optimizer plugin to use (takes priority over `--optim`), default is None.
            Available optimizers can be found in `optimizers/mapping.py`
        loss_type (Optional[str]): Custom loss_type name. Default is None, uses the model's built-in loss function.
            Available loss options can be found in `loss/mapping.py`
        metric (Optional[str]): Custom eval metric name. Default is None. Available eval_metric options can be found
            in `metrics/mapping.py`.
        callbacks (List[str]): Custom trainer callbacks, default is `[]`. Available callbacks can be found
            in `callbacks/mapping.py`.
        early_stop_interval (Optional[int]): The interval for early stopping. Training will be terminated if the
            `best_metric` does not improve for `early_stop_interval` evaluation periods (based on `save_steps`). It is
            recommended to set `eval_steps` and `save_steps` to the same value. The implementation can be found in the
            callback plugin. For more complex requirements, you can directly override the implementation in
            `callback.py`. Defaults to None.

        eval_use_evalscope (bool): Whether to use EvalScope for evaluation during training. Must be set to `True` to
            enable it. Refer to examples for usage details. Defaults to False.
        eval_dataset (List[str]): A list of evaluation dataset names. Multiple datasets can be specified, separated
            by spaces.
        eval_dataset_args (Optional[Union[str, dict]]): Arguments for the evaluation dataset(s), provided as a JSON
            string or a dictionary.
        eval_limit (Optional[int]): The maximum number of samples to use from the evaluation dataset. Defaults to None.
        eval_generation_config (Optional[Union[str, dict]]): Model inference configuration for evaluation, provided as
            a JSON string or a dictionary, e.g., `{'max_tokens': 512}`. Defaults to None.
        extra_eval_args (Optional[Union[str, dict]]): Extra arguments for evaluation, provided as a JSON string or a
            dictionary.

        use_galore (bool): Flag to indicate if Galore is used. Default is False.
        galore_target_modules (Optional[List[str]]): List of target modules for Galore. Default is None.
        galore_rank (int): Rank for Galore. Default is 128.
        galore_update_proj_gap (int): Update projection gap for Galore. Default is 50.
        galore_scale (float): Scaling factor for Galore. Default is 1.0.
        galore_proj_type (str): Projection type for Galore. Default is 'std'.
        galore_optim_per_parameter (bool): Flag to indicate if optimization is per parameter for Galore.
            Default is False.
        galore_with_embedding (bool): Flag to indicate if embedding is used with Galore. Default is False.
        galore_quantization (bool): Flag to indicate if use Q-Galore. Default is False.
        galore_proj_quant (bool): Flag to indicate if projection quantization is used for Galore. Default is False.
        galore_proj_bits (int): Number of bits for projection quantization. Default is 4.
        galore_proj_group_size (int): Group size for projection quantization. Default is 256.
        galore_cos_threshold (float): Cosine threshold for projection quantization. Default is 0.4.
        galore_gamma_proj (int): Gamma for projection quantization. Default is 2.
        galore_queue_size (int): Queue size for projection quantization. Default is 5.
        lisa_activated_layers (int): Number of activated layers for LISA. Default is 0.
        lisa_step_interval (int): Step interval for LISA activation. Default is 20.

        use_flash_ckpt (bool): Whether to enable DLRover Flash Checkpoint. When enabled, weights are first saved to
            shared memory and then asynchronously persisted to disk. Currently does not support the safetensors format.
            It is recommended to use this with `PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"` to prevent CUDA OOM
            errors during training. Defaults to False.
    """
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: Optional[int] = None
    tuner_backend: Optional[str] = None

    gradient_checkpointing: bool = True
    vit_gradient_checkpointing: Optional[bool] = None
    gradient_checkpointing_kwargs: Optional[Union[dict, str]] = None
    logging_first_step: bool = True
    logging_steps: int = 5
    router_aux_loss_coef: float = 0.
    enable_dft_loss: bool = False  # https://arxiv.org/abs/2508.05629
    enable_channel_loss: bool = False
    # Asymmetric presence-boolean CE weighting, applied ONLY to samples whose `channel` == presence_ce_channel
    # (e.g. the CLS-JSON roll-call dataset). At each presence value-token position (the `true`/`false` after a
    # `"presence":` key) the LM cross-entropy is scaled: w_true for a `true` target, w_false for a `false`
    # target. With w_true > w_false, predicting `false` for a GT-`true` finding is the hardest loss. The
    # true/false token ids are derived from the live tokenizer at runtime (never hardcoded), so changing the
    # base model just re-derives them. 1.0/1.0 leaves the loss untouched (feature off).
    presence_ce_w_true: float = 1.0
    presence_ce_w_false: float = 1.0
    presence_ce_channel: str = 'cls_json'
    # VICReg anti-collapse rank-reg on the 3D encoder's pre-projector tokens (backbone._rankreg_feats).
    # lambda 0 => off (no compute). var floors each dim's std at gamma; cov (the operative term per the
    # collapse diagnostic) decorrelates dims to raise effective rank. cov is computed on a token subsample.
    # PS3 (D3) selection-head focal loss weight; only used when the model was built with --vision_3d_ps3.
    vision_3d_ps3_sel_lambda: float = 1.0
    # Box head (only when the model was built with --vision_3d_box_head): total-loss weight, weight of the
    # attention-on-box term inside the head loss, and dataset channels whose boxes do not supervise the head.
    vision_3d_box_head_lambda: float = 1.0
    vision_3d_box_head_attn_lambda: float = 1.0
    vision_3d_box_head_exclude_channels: str = ''
    # 'hungarian_any' (06-Nov): minimum-cost matching among ALL boxes of the same answer, label ignored -- for shuffled
    #   lists whose label follows the box (anatomy: every label unique, so 'hungarian' degenerates to 'order').
    # 'order': box query k is trained on the k-th GT box of the answer (original). 'hungarian': targets are
    #   re-assigned among same-label boxes of the same answer by minimum-cost matching (order-free set loss).
    vision_3d_box_head_match: str = 'order'
    # Grounding attention loss (vision_3d/ground_attn.py, 06-Nov): at every coordinate-digit query of a `"bbox_3d"`
    #   array, -log(share of the visual attention that lands on the visual tokens -- fast cells and inline crop
    #   tokens -- overlapping that array's GT box), mean over heads in probability space, in the full-attention
    #   layers. Added per MICRO-batch (like the box head): scale with gradient accumulation. 0 = off (no capture).
    #   layers: comma list of decoder layer indices ('' = every full-attention layer); numbers: 'all' 6 numbers or
    #   'first3' (the centre, with CT_BOX_FORMAT=center); max_queries per sample (random subset); vis_floor: hinge
    #   on the total visual share (0 = off); channels: comma list of dataset channels to supervise ('' = all).
    vision_3d_ground_attn_lambda: float = 0.0
    vision_3d_ground_attn_layers: str = ''
    vision_3d_ground_attn_numbers: str = 'all'
    vision_3d_ground_attn_max_queries: int = 64
    vision_3d_ground_attn_vis_floor: float = 0.0
    vision_3d_ground_attn_channels: str = ''
    # 'remaining' (default): queries that choose the next box (first z0 digits, while the written prefix matches
    #   several boxes) target the UNION of the answer's not-yet-written boxes -- order-free (shuffled lists) and
    #   anti-loop (never the boxes already written); 'own': each query targets its own array's box only.
    vision_3d_ground_attn_target: str = 'remaining'
    # Distance-aware coordinate loss on the LM's own digit tokens inside every `"bbox_3d": [...]` of the answer
    #   (teacher-forced). Each digit's softmax over the ten digit tokens is scored by the EXPECTED |value error|
    #   it implies, place-weighted: (place/100) * sum_d p(d) |d - d_gt| (hundreds digit off by 3 -> 3.0, tens
    #   digit off by 3 -> 0.3), so a wrong coordinate costs more the further it is from the GT -- unlike CE,
    #   which charges 199-vs-200 the same as 900-vs-200. Summed over digit tokens / num_items_in_batch (like the
    #   LM loss, so no grad-accumulation rescaling). 0 = off. Channels: comma list to restrict ('' = all).
    coord_dist_loss_lambda: float = 0.0
    coord_dist_loss_channels: str = ''
    # Box-overlap loss on the LM's own coordinates (same digit positions): each coordinate's soft value
    #   (sum_digits place * E[digit], teacher-forced) -> predicted box -> 1 - Dice (or 1 - GIoU) vs the GT box.
    #   Dice/IoU have no gradient while boxes do not overlap; 'giou' does. Summed over boxes / the LM-loss token
    #   count (one box weighs like one token at lambda 1). 0 = off. Uses coord_dist_loss_channels too.
    coord_box_loss_lambda: float = 0.0
    coord_box_loss: str = 'dice'
    vision_3d_rankreg_lambda: float = 0.0
    vision_3d_rankreg_var_w: float = 1.0
    vision_3d_rankreg_cov_w: float = 1.0
    vision_3d_rankreg_gamma: float = 1.0
    vision_3d_rankreg_max_tokens: int = 2048
    # FAST-channel anti-collapse (post-proj <video> tokens). The fast tokens were observed to collapse to
    # rank ~1 (norm exploding, reldiff dropping) while the pre-proj encoder stayed high-rank. These regularise
    # the fast projection directly. All 0 => off (no compute).
    vision_3d_rankreg_fast_lambda: float = 0.0   # VICReg var+cov on the post-proj fast tokens
    vision_3d_proj_ortho_lambda: float = 0.0     # ||WᵀW-I|| on proj_fast Linears (keep full-rank, bound norm)
    vision_3d_proj_fast_wd: float = 0.0          # L2 (weight-decay) on proj_fast weights (curb norm blow-up)
    # ViT warmup-freeze: freeze the pretrained 3D encoder BLOCKS for the first N optimizer steps (the new
    # adapter/patch-embed learn first, protecting the tower during the early window where collapse sets in).
    # 0 => off. Applied via a callback that toggles requires_grad; the params stay in the optimizer.
    vision_3d_vit_freeze_steps: int = 0
    # 26-Nov speed recipe: after `vision_3d_freeze_lower_after_steps` steps, freeze the 3D encoder's patch embed +
    # pos_embed + blocks[0:vision_3d_freeze_lower_blocks] (backward then stops there). 0 blocks => off.
    vision_3d_freeze_lower_blocks: int = 0
    vision_3d_freeze_lower_after_steps: int = 0
    # Log the collapse detector (centered effective rank + top singular-value fraction of the pre-proj tokens
    # that the forward ALREADY computed -> no extra forward). Tracks the 12->1 rank collapse from Phase-0.
    log_collapse_metrics: bool = False
    # Per-tag AUROC on the cls_json val set (teacher-forced P(true) at each presence boolean position),
    # computed at every eval. Reuses the presence-weighting machinery (runtime true/false ids, channel gate).
    # Needs per_device_eval_batch_size >= 2 (batch-1 eval compacts labels -> misaligned). Tags are scored by
    # slot (order of appearance in the fixed roll-call); eval_cls_auc_tags optionally names the slots.
    eval_cls_auc: bool = False
    eval_cls_auc_tags: Optional[str] = None
    # Log TRAIN token accuracy with Liger (Liger fuses CE -> no logits in training -> the built-in acc is
    # eval-only). On logging steps only, compute acc from hidden_states[-1] + lm_head (chunked, bounded
    # memory). Off by default (adds a full-vocab projection on logging steps).
    log_train_acc: bool = False
    safe_serialization: bool = True
    max_shard_size: str = '5GB'

    weight_decay: float = 0.1
    adam_beta2: float = 0.95
    lr_scheduler_type: str = 'cosine'
    lr_scheduler_kwargs: Optional[Union[dict, str]] = None
    report_to: List[str] = field(default_factory=lambda: ['tensorboard'])
    dataloader_num_workers: Optional[int] = None
    dataloader_persistent_workers: bool = False
    dataloader_prefetch_factor: Optional[int] = None
    use_liger_kernel: bool = False

    # extra
    check_model: bool = True
    acc_strategy: Literal['token', 'seq'] = 'token'
    train_dataloader_shuffle: bool = True
    group_by_length: bool = False
    max_epochs: Optional[int] = None
    aligner_lr: Optional[float] = None
    vit_lr: Optional[float] = None
    use_logits_to_keep: Optional[bool] = None
    ds3_gather_for_generation: bool = True
    resume_only_model: bool = False

    # plugins
    optimizer: Optional[str] = None
    loss_type: Optional[str] = field(default=None, metadata={'help': f'loss_func choices: {list(loss_map.keys())}'})
    eval_metric: Optional[str] = None
    callbacks: List[str] = field(default_factory=list)
    # early_step
    early_stop_interval: Optional[int] = None

    # train-eval loop args
    eval_use_evalscope: bool = False
    eval_dataset: List[str] = field(default_factory=list)
    eval_dataset_args: Optional[Union[str, dict]] = None
    eval_limit: Optional[int] = None
    eval_generation_config: Optional[Union[str, dict]] = None
    extra_eval_args: Optional[Union[str, dict]] = None

    # Value copied from SftArguments
    tuner_type: Optional[str] = None

    # galore
    use_galore: bool = False
    galore_target_modules: Optional[List[str]] = None
    galore_rank: int = 128
    galore_update_proj_gap: int = 50
    galore_scale: float = 1.0
    galore_proj_type: str = 'std'
    galore_optim_per_parameter: bool = False
    galore_with_embedding: bool = False
    galore_quantization: bool = False
    galore_proj_quant: bool = False
    galore_proj_bits: int = 4
    galore_proj_group_size: int = 256
    galore_cos_threshold: float = 0.4
    galore_gamma_proj: int = 2
    galore_queue_size: int = 5
    # lisa
    lisa_activated_layers: int = 0
    lisa_step_interval: int = 20

    # dlrover flash_checkpoint
    use_flash_ckpt: bool = False

    @staticmethod
    def _patch_liger_kernel():
        # fix logits_to_keep
        from liger_kernel.transformers.model import loss_utils
        origin_LigerForCausalLMLoss = loss_utils.LigerForCausalLMLoss

        def LigerForCausalLMLoss(hidden_states, *args, **kwargs):
            hidden_states = hidden_states.contiguous()
            for key in ['cu_seq_lens_q', 'cu_seq_lens_k', 'max_length_q', 'max_length_k']:
                kwargs.pop(key, None)
            return origin_LigerForCausalLMLoss(hidden_states, *args, **kwargs)

        loss_utils.LigerForCausalLMLoss = LigerForCausalLMLoss

    def _init_liger(self):
        if self.use_liger_kernel:
            assert is_liger_available(), 'use_liger_kernel requires liger_kernels, try `pip install liger-kernel`'
            try:
                self._patch_liger_kernel()
            except Exception:
                logger.warning('Failed to patch liger_kernel')

    def _init_callbacks(self):
        if self.lisa_activated_layers > 0:
            self.callbacks.append('lisa')
        if self.tuner_type == 'adalora':
            self.callbacks.append('adalora')
        if self.early_stop_interval is not None and self.early_stop_interval > 0:
            self.callbacks.append('early_stop')
        fsdp_config = getattr(self, 'fsdp_config', {})
        if isinstance(fsdp_config, dict) and fsdp_config.get('activation_cpu_offload', False):
            self.callbacks.append('activation_cpu_offload')

    def __post_init__(self):
        if hasattr(self, 'output_dir'):
            self.output_dir = os.path.abspath(os.path.expanduser(self.output_dir))
        if is_mp() and self.use_liger_kernel:
            raise ValueError('liger_kernel does not support device_map. '
                             'Please use DDP/DeepSpeed for multi-GPU training.')

        if self.optimizer is None and (self.vit_lr is not None or self.aligner_lr is not None):
            self.optimizer = 'multimodal'
        self._init_callbacks()
        if self.gradient_accumulation_steps is None:
            world_size = get_dist_setting()[2]
            self.gradient_accumulation_steps = max(1, math.ceil(16 / self.per_device_train_batch_size / world_size))
            logger.info(f'Setting args.gradient_accumulation_steps: {self.gradient_accumulation_steps}')
        if self.lr_scheduler_kwargs:
            self.lr_scheduler_kwargs = json_parse_to_dict(self.lr_scheduler_kwargs)
        if 'wandb' in self.report_to:
            os.environ.setdefault('WANDB_PROJECT', 'ms-swift')
        if self.vit_gradient_checkpointing is None:
            self.vit_gradient_checkpointing = self.gradient_checkpointing
        if self.gradient_checkpointing_kwargs:
            self.gradient_checkpointing_kwargs = json_parse_to_dict(self.gradient_checkpointing_kwargs)
        self._init_liger()
        if self.dataloader_num_workers is None:
            if platform.system() == 'Windows':
                self.dataloader_num_workers = 0
            else:
                self.dataloader_num_workers = 1
            logger.info(f'Setting args.dataloader_num_workers: {self.dataloader_num_workers}')
        if self.dataloader_prefetch_factor is None and self.dataloader_num_workers > 0:
            self.dataloader_prefetch_factor = 2
        if self.eval_use_evalscope:
            try:
                import evalscope
            except ImportError:
                raise ImportError('evalscope is not installed, please install it by `pip install evalscope`')
            self.eval_dataset_args = json_parse_to_dict(self.eval_dataset_args)
            self.eval_generation_config = json_parse_to_dict(self.eval_generation_config)
            self.extra_eval_args = json_parse_to_dict(self.extra_eval_args)


@dataclass
class TrainingArguments(TrainArgumentsMixin, HfTrainingArguments):

    def __post_init__(self):
        TrainArgumentsMixin.__post_init__(self)
        HfTrainingArguments.__post_init__(self)


@dataclass
class Seq2SeqTrainingArguments(TrainArgumentsMixin, HfSeq2SeqTrainingArguments):

    def __post_init__(self):
        TrainArgumentsMixin.__post_init__(self)
        HfSeq2SeqTrainingArguments.__post_init__(self)
