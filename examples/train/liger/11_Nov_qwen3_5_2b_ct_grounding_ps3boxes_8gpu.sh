#!/usr/bin/env bash
#SBATCH --job-name=qwen35_2b_ps3boxes_lr1e5
#SBATCH --partition=h100
#SBATCH --qos=train                # 14d cap -> resubmit once with --resume_from_checkpoint for the rest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=48
#SBATCH --mem=400G                 # bs2: real avg ~94 GiB -> ~23% eff. 950G got 100315 reaped (RAM eff 9.9%); 950G is only for bs4
                                   # check the real ratio: scontrol show job <id> | grep AdminComment (sacct MaxRSS over-counts)
#SBATCH --nodelist=qrnd4          # 11-Nov: qrnd4 (was excluded for CUDA-init failures 2/4-Nov; rebooted 9-Nov, smoke_11_Nov_ps3boxes passed on it)
#SBATCH --time=14-00:00:00
#SBATCH --output=/cache/fast_data_nas71/janhavi/VLM_qure/vlm/swift/examples/train/liger/logs/%x-%j.out
#SBATCH --error=/cache/fast_data_nas71/janhavi/VLM_qure/vlm/swift/examples/train/liger/logs/%x-%j.err
#
# 12-Nov RESTART (lr 1e-5): the first attempt at lr 2e-5 (job 112384, cancelled at ~step 600) re-warmed past the 06-Nov
# run's decayed lr (~7e-6) and undid checkpoint-4500: free-gen single-target "right nodule" SegMed largest 0.29 -> 0.13,
# QCT smallest 0.35 -> 0.09 at its ck500, nodule-list box IoU 0.48 -> 0.43 (06-Nov ck5300 held steady -> not more steps).
# Now: lr 1e-5 (vit 1e-5, aligner 1e-4 = same ratios) + BOX_HEAD_EXCLUDE_CHANNELS=nod_single,qct_single. Data unchanged.
#
# 11-Nov PS3-BOXES run = the 06-Nov ground-attn run below (job 104558), warm-started from ITS checkpoint-4500
# (weights only, snapshotted to vlm_ckpts/11_Nov_warm_from_06nov_ck4500 so the old run's checkpoint rotation cannot
# delete it while this job is queued). Same model flags, losses and lambdas; only the DATA changes:
#   * single-target rows ("largest / smallest / lobe nodule", answer = ONE box) now carry a per-row `ps3_boxes`
#     column = EVERY nodule of the scan (target included, 0-1000 [z0,z1,x0,y0,x1,y1]). The template uses it instead
#     of the answer's boxes for PS3 (swift/utils/ct_boxes.ps3_boxes_for_sample), and it overrides
#     PS3_EXCLUDE_CHANNELS per row -> nod_single / qct_single now (a) supervise the selector with all nodules (no
#     false negatives) and (b) get GT-centred training crops on min(#nodules, 4) of the scan's nodules instead of
#     none. Diagnosis (ck4300 free-gen eval): nodules outside every crop are found 0-2% vs 21-51% inside one;
#     box_attn_in/nod_single ~0.3 vs ~0.81 for nod_bbox; single-target rows outnumbered list rows 460k : 304k and
#     pushed the model to answer "1 abnormality".
#   * SegMed single-target downsampled to one question per scan: 361,892 -> 180,946 (largest/smallest ~50/50).
#   * SegMed count-shuffled file: 11_nov copy with 4 corrupted lines fixed (06_nov had bit-flipped keys).
# Check: box_attn_in/nod_single + qct_single rise towards nod_bbox; ps3 selector recall (flat ~0.57 on 06-Nov) moves;
# free-gen count-first eval (infer_eval/eval_grounding_freegen.py --two_pass, + --oracle_count) vs 06-Nov ck4300.
#
# 06-Nov GROUND-ATTN run = the 05-Nov crop-fix run below, warm-started from ITS latest checkpoint (WARM, set at submit),
# with the 06-Nov grounding changes (diagnosis: free generation does not localise -- ck700/ck800 centre error 190 vs
# 155-164 for a constant median box, answers loop / repeat one box; the coordinate digits' attention on the GT region
# is at chance for fast AND crop tokens; crops sat in fixed RoPE slots unrelated to their location):
#   GROUND_ATTN_LAMBDA=0.0125   grounding attention loss on the LLM's coordinate-digit attention (ground_attn.py).
#                               Added per MICRO-batch: 0.1 effective / grad accum 8 = 0.0125 (smoke: 0.1 at accum 1)
#   GROUND_ATTN_TARGET=remaining  digits that choose the next box target the UNION of the not-yet-written boxes (anti-loop)
#   GROUND_ATTN_VIS_FLOOR=0.02  hinge on the digits' total visual-attention share (0.05 in the smoke jumped 0.02 -> 0.55)
#   PS3_INLINE_ROPE=spatial     inline crop tokens at their true location in the fast grid's RoPE frame
#   PS3_GT_FRAC=0.5 PS3_JITTER=0.5  phase-3 training crops: GT-centred with ~pass-1-sized error (two-pass zoom at eval)
# DATA (06-Nov, coordinate format unchanged [z0,z1,x0,y0,x1,y1]): count-first answers ("N nodules:\n[...]") with
#   shuffled box order + single-target prompts (largest / smallest / lobe ...). Single-target channels do not
#   supervise the PS3 selector (their answers name ONE nodule -> the others would become false negatives).
# Judge with infer_eval/eval_grounding_freegen.py (free generation; --two_pass) + ground_attn_in vs
#   ground_attn_chance per channel -- NOT the teacher-forced coord metrics.
#
# 8x H100 PS3 INLINE run (04-Nov): the 4-GPU inline config below on 8 GPUs -> per-device batch 2, grad accum 8
# (8 x 2 x 8 = 128, same effective batch); aux lambdas = 1/2 of the 8-GPU accum-4 config's (box head 0.025, PS3
# selection 0.5, rankreg / rankreg_fast / proj_ortho 0.5, proj_fast_wd 5e-6).
##
# 05-Nov CROP-FIX run = the 04_Nov PS3-inline 8x H100 run below, warm-started from ITS latest checkpoint, plus the
# fixes from the 05-Nov LLM diagnosis (infer_eval/llm_crop_why.py: the LLM ignored the inline crops because
#   (a) visual embeddings entered at norm ~125 (fast) / ~204 (crops) vs ~0.67 for text -> residual updates and
#       gradients at those positions were ~1e-4 / ~1e-6 of text's;
#   (b) proj_fast([t,t]) put every crop embedding on one direction (pairwise cos 0.97) -> no query could pick one;
#   (c) the zero-init crop position stayed at norm 0.2 vs 204 content -> invisible;
#   and the coordinate digits were trained only by distance-blind CE):
#   EMBED_NORM=true          fast + crop embeddings RMS-normalised to the text-embedding RMS (measured, saved)
#   PS3_CROP_PROJ=true       dedicated crop projector: mean-centred -> LayerNorm -> MLP (folded from proj_fast)
#   PS3_INLINE_POS=scaled    crop positions output-normalised at 0.5x content scale, trained at the aligner LR
#   COORD_DIST_LAMBDA=1.0    expected |value error| loss on every bbox_3d digit token (place-weighted)
#   COORD_BOX_LAMBDA=5.0     1 - GIoU of the LM's soft-argmax box vs the GT box (COORD_BOX_LOSS=giou)
# Check after ~200 steps with llm_crop_why.py / llm_grounding_deepdive.py: crop gradient share >> 0.4%, crop pairwise
# cos << 0.97, in-nodule crop logits above other crops, crop-swap KL >> 0.001.
#
# PS3 INLINE run (04-Nov, option D): the 4x H100 bbox_reordered run below + --vision_3d_ps3_inline true -> the 16
# PS3 crops (16 x 8x6x6 = 4608 tokens) ALSO go through the LLM sequence after the 1024 fast tokens, so the LM itself
# attends to high-res tokens when writing boxes. Sequences grow ~3x, so per-device batch 4 -> 2 with grad accum
# 8 -> 16 (same effective batch 4 GPUs x 2 x 16 = 128); aux lambdas are therefore 1/4 of the 8-GPU config's
# (they are added per micro-batch): box head 0.0125, PS3 selection 0.25, rankreg / rankreg_fast / proj_ortho 0.25,
# proj_fast_wd 2.5e-6. Smoke-tested: smoke_04_Nov_ps3_inline.sbatch (job 100021).
#
# 4x H100 VARIANT (04-Nov): identical to 04_Nov_qwen3_5_2b_ct_grounding_bbox_reordered.sh except 4 GPUs with
# gradient_accumulation_steps 8 (was 4 on 8 GPUs) -> same effective batch (4 x 4 x 8 = 128), so LR/schedule are unchanged;
# ~2x wall-clock per step. Used because no 8-GPU H100 node was free (qrnd4 has a dead GPU, 04-Nov).
# The trainer adds auxiliary losses once per MICRO-batch, so their weight vs the LM loss scales with grad accum:
# every aux lambda is HALVED here (box head 0.05->0.025, PS3 selection 1.0->0.5, rankreg / rankreg_fast /
# proj_ortho 1.0->0.5, proj_fast_wd 1e-5->5e-6) so the effective weights equal the 8-GPU config's.
#
# 04-Nov GROUNDING run = the 2_nov Fix 1 + box-head run, warm-started from its checkpoint-2500, with three fixes for
# the box head (diagnosis 04-Nov: box-head IoU 0.072 on single-nodule studies vs 0.007 on multi-nodule ones):
#   1. order-free box-head loss (BOX_HEAD_MATCH=hungarian): targets re-assigned among same-label boxes of an answer;
#   2. SegMed nodule answers with boxes sorted by centre (z, y, x): *_04_Nov2026_bbox_reordered.json (PE dropped: mount down)
#      (built by data_preparation/ct_vlm/build_bbox_reordered_04_Nov.py; source files untouched);
#   3. fewer GT-centred PS3 crops in training (PS3_GT_FRAC=0.25, was 0.5): inference only has predicted crops.
# Everything else is identical to 2_nov_qwen3_5_2b_ct_grounding_fix1.sh. Fresh optimizer/scheduler (warm start, not a
# resume: the data files changed). The 2-Nov notes below still apply.
#
# 2-Nov GROUNDING run = the 30_oct grounding run + Fix 1 (live slow cross-attention) + optional box head.
# Why: the 30_oct diagnosis (memory: slowfast-crossattn-gate-dead) found the tanh cross-attn gate never opened in
# ANY slow-fast run -> slow tokens / PS3 crops / B2 tags had zero effect, and the fast 16x8x8 grid alone cannot
# localise nodules (ceiling IoU 0.01). Same warm start, same datasets as 30_oct.
# Warm-started from the 6_oct final checkpoint and trained ONLY on the 6_oct run's grounding (box-answer) datasets. No tool-calling data. Every toggle in the GROUNDING TOGGLES block falls back to the old behaviour when false/empty.
#
# WARM-START, NOT a resume: B1 changes the LLM positions of the fast tokens, D1 changes the encoder's input
# scale and D3 adds new modules -> fresh optimizer/scheduler, weights from WARM. Never flip these on a
# --resume_from_checkpoint of a run that trained without them.
#
# Smoke-tested first with smoke_30oct_grounding.sbatch (4x L40S, all toggles on). PS3 ships the native int16
# volume through the dataloader (~+35% host RAM / /dev/shm per sample) -- watch MaxRSS against --mem.

# ======================== GROUNDING TOGGLES (true/false; empty = off) ========================
FAST_ROPE_3D=true             # B1: 3D M-RoPE (z,y,x) positions for the fast <video> tokens instead of a 1D ramp
CT_INPLANE_TOKENS=16          # D1: in-plane-first resize; 16 -> 512 px in-plane, ~46 slabs at 12k tokens. '' = isotropic (old)
FAST_GRID_OVERRIDE=           # D2: e.g. 8,11,11 (ablation). Wins over WARM's saved 16,8,8. '' = keep saved grid (16,8,8)
CROSSATTN_POS=true            # B2: (z,y,x) position tags on the slow cross-attn keys/values (zero-init, incl. PS3 crops)
CROSSATTN_POS_N_FREQ=8        #     Fourier bands per axis for those tags
PS3=true                      # D3: PS3 selective high-res crops appended to the slow cross-attn K/V
PS3_K=16                      #     crops per volume (fixed; every rank always encodes K). 16 (was 8): gt_frac 0.5 -> 8 GT-centred crops in training = 96.5% of segmed boxes get their own crop (88.5% of answers fully covered) vs 83%/60% at K=8; more predicted crops at inference
PS3_CROP=16,96,96             #     native slices,px,px per crop
PS3_ZOOM=2.0                  #     in-plane upsampling of each crop (crop px * zoom must be a multiple of 32)
PS3_INJECT_LAYERS=            #     phase 2: e.g. 5,11,17,23 (low-res KV injection, zero-gated). '' = phase 1
PS3_INLINE=true               #     option D: crops also spliced into the LLM sequence (+4608 tokens/volume)
EMBED_NORM=true               # 05-Nov (a): visual embeddings at text-embedding scale
PS3_CROP_PROJ=true            # 05-Nov (b): dedicated mean-centred crop projector
PS3_INLINE_POS=scaled         # 05-Nov (c): visible, bounded crop positions ('zero' = old)
COORD_DIST_LAMBDA=1.0         # 05-Nov: distance-aware coordinate-digit loss (0 = off). Normalised like the LM loss.
COORD_BOX_LAMBDA=5.0          # 05-Nov: box-overlap loss on the LM's soft-argmax box (one box ~ one token at 1.0; 0 = off)
COORD_BOX_LOSS=giou           #     1 - GIoU: rises as overlap falls and keeps rising (with gradient) once the boxes no longer overlap; 'dice' has none then
PS3_GT_FRAC=0.25              #     share of the K crops centred on GT boxes in TRAINING (06-Nov: 0.25 -> 4 of 16; 0.5 leaked box
                              #     locations through the spatial crop positions -- "box where the crops are" shortcut).
                              #     Does NOT train the selector (its focal loss is independent); it sets how often the LLM
                              #     sees crops that contain the findings it must box (what the attention loss needs)
PS3_JITTER=0.5                #     06-Nov: GT-centre jitter, fraction of crop size (~+-0.75 fast cell = pass-1 error)
PS3_INLINE_ROPE=spatial       #     06-Nov: crop tokens at their true location in the fast grid's RoPE frame ('slot' = old)
GROUND_ATTN_LAMBDA=0.0125     #     06-Nov: grounding attention loss weight per micro-batch (0.1 effective at accum 8; 0 = off)
GROUND_ATTN_TARGET=remaining  #     'remaining' = choice digits target all not-yet-written boxes (anti-loop); 'own'
GROUND_ATTN_VIS_FLOOR=0.02    #     hinge on the coordinate digits' total visual-attention share (0 = off)
GROUND_ATTN_MAX_QUERIES=64    #     digit queries per sample (choice queries always kept, the rest subsampled)
GROUND_ATTN_LAYERS=           #     '' = all 6 full-attention layers (3,7,11,15,19,23)
PS3_SEL_LAMBDA=0.5            #     selection-head focal-loss weight
PS3_EXCLUDE_CHANNELS=anat_loc,omnict_bbox,seg_anat_abn,omnict_qa,nod_single,qct_single  # anatomy boxes do NOT supervise selection.
                              #     11-Nov: nod_single / qct_single rows carry `ps3_boxes`, which overrides this list per row
                              #     (all of the scan's nodules -> selector + GT crops). Rows WITHOUT the field keep the old rule.
SLOW_MAX_TOKENS=12000         # low-res slow cap; PS3 crop tokens (K*288 at the defaults) are added on top automatically
# ---- Fix 1 + box head (2-Nov). Defaults of the flags = old behaviour; old checkpoints load unchanged. ----
CROSSATTN_GATE_MODE=zero_out  # Fix 1: 'zero_out' = zero-init o_proj + linear (1+gate) scale. 'tanh' = old (dead) gate
CROSSATTN_REINIT=auto         #     auto: re-init the WARM checkpoint's noise-drifted tanh-era blocks (never a zero_out ckpt)
BOX_HEAD=true                 # box head: LLM state at each "bbox_3d": [ points over slow+PS3 tokens -> box (L1+GIoU)
BOX_HEAD_DIM=512              #     head width / heads
BOX_HEAD_HEADS=8
BOX_HEAD_LAMBDA=0.025          #     weight of the head loss in the total loss. Aux losses are added per micro-batch, so with grad accum 4 the
                              #     effective weight vs the LM loss is 4x this: 0.05 -> 0.2 (head loss starts ~13 vs LM ~0.5). 0.2 here gave loss 13.2 (job 93786)
BOX_HEAD_ATTN_LAMBDA=1.0      #     weight of the attention-on-GT-box term inside the head loss
BOX_HEAD_MATCH=hungarian_any  #     06-Nov: order-free set loss among ALL boxes of an answer (shuffled lists, label after the box:
                              #     with 'hungarian' the unique anatomy labels made it 'order' -> random targets, anat IoU 0.67 -> 0.07).
                              #     'hungarian' = among same-label boxes; 'order' = k-th query -> k-th GT box
BOX_HEAD_EXCLUDE_CHANNELS=nod_single,qct_single  # 12-Nov: single-target answers do NOT train the head ('' = all box datasets).
                              #     grad diag (job 113833): the head's own grads = 90% of the norm; on single-target rows its box
                              #     lands on NO finding (it cannot rank nodules by size -> regresses between them). Lists/anatomy keep it.

GROUNDING_ARGS=(--vision_3d_fast_rope_3d "$FAST_ROPE_3D" --vision_3d_ps3 "$PS3"
                --vision_3d_crossattn_pos "$CROSSATTN_POS" --vision_3d_crossattn_pos_n_freq "$CROSSATTN_POS_N_FREQ")
[ -n "$CT_INPLANE_TOKENS" ] && GROUNDING_ARGS+=(--ct_inplane_tokens "$CT_INPLANE_TOKENS")
[ -n "$CROSSATTN_GATE_MODE" ] && GROUNDING_ARGS+=(--vision_3d_crossattn_gate_mode "$CROSSATTN_GATE_MODE"
                                                  --vision_3d_crossattn_reinit "$CROSSATTN_REINIT")
if [ "$BOX_HEAD" = true ]; then
    GROUNDING_ARGS+=(--vision_3d_box_head true --vision_3d_box_head_dim "$BOX_HEAD_DIM"
                     --vision_3d_box_head_heads "$BOX_HEAD_HEADS" --vision_3d_box_head_lambda "$BOX_HEAD_LAMBDA"
                     --vision_3d_box_head_attn_lambda "$BOX_HEAD_ATTN_LAMBDA" --vision_3d_box_head_match "$BOX_HEAD_MATCH")
    [ -n "$BOX_HEAD_EXCLUDE_CHANNELS" ] && GROUNDING_ARGS+=(--vision_3d_box_head_exclude_channels "$BOX_HEAD_EXCLUDE_CHANNELS")
fi
[ -n "$FAST_GRID_OVERRIDE" ] && GROUNDING_ARGS+=(--vision_3d_fast_grid_override "$FAST_GRID_OVERRIDE")
if [ "$PS3" = true ]; then
    GROUNDING_ARGS+=(--vision_3d_ps3_k "$PS3_K" --vision_3d_ps3_crop "$PS3_CROP" --vision_3d_ps3_zoom "$PS3_ZOOM"
                     --vision_3d_ps3_sel_lambda "$PS3_SEL_LAMBDA" --vision_3d_ps3_exclude_channels "$PS3_EXCLUDE_CHANNELS"
                     --vision_3d_ps3_gt_frac "$PS3_GT_FRAC" --vision_3d_ps3_inline "$PS3_INLINE"
                     --vision_3d_embed_norm "$EMBED_NORM" --vision_3d_ps3_crop_proj "$PS3_CROP_PROJ"
                     --vision_3d_ps3_inline_pos "$PS3_INLINE_POS" --coord_dist_loss_lambda "$COORD_DIST_LAMBDA"
                     --coord_box_loss_lambda "$COORD_BOX_LAMBDA" --coord_box_loss "$COORD_BOX_LOSS"
                     --vision_3d_ps3_jitter "$PS3_JITTER" --vision_3d_ps3_inline_rope "$PS3_INLINE_ROPE"
                     --vision_3d_ground_attn_lambda "$GROUND_ATTN_LAMBDA" --vision_3d_ground_attn_target "$GROUND_ATTN_TARGET"
                     --vision_3d_ground_attn_vis_floor "$GROUND_ATTN_VIS_FLOOR"
                     --vision_3d_ground_attn_max_queries "$GROUND_ATTN_MAX_QUERIES")
    [ -n "$GROUND_ATTN_LAYERS" ] && GROUNDING_ARGS+=(--vision_3d_ground_attn_layers "$GROUND_ATTN_LAYERS")
    [ -n "$PS3_INJECT_LAYERS" ] && GROUNDING_ARGS+=(--vision_3d_ps3_inject_layers "$PS3_INJECT_LAYERS")
fi
# ==============================================================================================

set -euo pipefail
set +u
source /cache/fast_data_nas71/janhavi/miniconda3/etc/profile.d/conda.sh
conda activate swift_july
set -u
cd /cache/fast_data_nas71/janhavi/VLM_qure/vlm/swift

MODEL=Qwen/Qwen3.5-2B                         # base skeleton for --vision_3d_model (the 3D ViT source)
# Warm-start weights: FINAL checkpoint of the completed 6_oct 2B slow-fast run (job 49104, step 18104/18104).
# Weights only. NO tool tokens / tool-calling data in this run: vocab stays exactly as in 6_oct.
# Warm start (weights only, fresh optimizer -- new data format + new losses): latest 05_Nov crop-fix checkpoint, e.g.
#   /cache/fast_data_nas71/janhavi/vlm_ckpts/05_Nov_qwen3_5_2b_ct_grounding_cropfix/v0-20261105-203012/checkpoint-800
# 11-Nov: weights of 06_Nov_qwen3_5_2b_ct_grounding_attn/v2-20261106-162305/checkpoint-4500 (no optimizer / rng)
WARM=${WARM:-/cache/fast_data_nas71/janhavi/vlm_ckpts/11_Nov_warm_from_06nov_ck4500}

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TRITON_CACHE_DIR=/tmp/triton_${SLURM_JOB_ID:-$$}   # node-local; ~/.triton hit home quota (job 52465)
mkdir -p "$TRITON_CACHE_DIR"
# Tokenized-dataset caches OFF the home dir (~/.cache/modelscope/hub/datasets hit home quota -> job 52465 died in tokenization)
export MODELSCOPE_CACHE=/mnt/scratch/janhavi/.cache/modelscope
export HF_DATASETS_CACHE=/mnt/scratch/janhavi/.cache/hf_datasets
mkdir -p "$MODELSCOPE_CACHE" "$HF_DATASETS_CACHE"
export CT_DATASET_CHANNELS=1                 # tag each dataset with a `channel` (per-channel loss)
export NPROC_PER_NODE=8
export MASTER_PORT=$((29600 + ${SLURM_JOB_ID:-0} % 1000))   # shares qrnd2 with another torchrun job: 29500 is taken
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export USE_HF=1
export MAX_PIXELS=$((3500 * 3500))
export VLLM_FORCE_FA2=1                       # H100 FA3 PTX crash guard
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=7200      # tolerate slow first-time tokenization
export TORCH_NCCL_ENABLE_MONITORING=1

CT_WINDOWS="lung,mediastinum,abdomen,liver,bone,brain,subdural,stroke,temporal_bone,soft_tissue"
DS_CONFIG=/cache/fast_data_nas71/janhavi/VLM_qure/vlm/swift/examples/train/liger/ds_zero2_overlap.json

# Output on nas71 (05-Nov): the shared /mnt/scratch ceph filled to 100% and killed job 102593 at step ~105
# (OSError 122 in the TensorBoard writer). Steps 1-100 live in the scratch dir below.
OUTPUT_DIR=/mnt/scratch/janhavi/vlm_ckpts/11_Nov_qwen3_5_2b_ct_grounding_ps3boxes_lr1e5   # 12-Nov restart (1st attempt at lr 2e-5 = job 112384 in .../11_Nov_qwen3_5_2b_ct_grounding_ps3boxes); 11-Nov: scratch (97% full, ~940G free at setup; 6 ckpts x 38G = ~230G)
mkdir -p "$OUTPUT_DIR"
# Optional resume (full DeepSpeed state: weights incl. proj_crop/embed norms + buffers, optimizer, scheduler, data
# position). WARM must stay the original warm-start ckpt so the model is built identically before the state loads.
#   RESUME=/mnt/scratch/janhavi/vlm_ckpts/05_Nov_qwen3_5_2b_ct_grounding_cropfix/v0-20261105-164203/checkpoint-100
RESUME=${RESUME:-}

# Data: the grounding (box-answer) datasets of the 6_oct run, each used IN FULL (no #N subsampling).
# Selected from the 6_oct mix as the datasets whose answers contain bbox_3d boxes; dropped from 6_oct: cls_json,
# cls tokens, mini/cls reports, KG, report comparison, nodule_fpr and segmed_nodule_qa (no boxes in answers).
# No tool-calling data, no tool wrappers.
DATA=/cache/fast_data_nas71/janhavi/data/ct_final_data/train
DATASET_PATHS=(
    # 06-Nov grounding data: count first, shuffled box order, single-target prompts; coordinates unchanged.
    # 11-Nov: single-target files carry `ps3_boxes` (all of the scan's nodules) -> PS3 crops + selector on every nodule.
    "$DATA/11_nov_2026_segmed_nodule_bbox_count_shuffled_training.json"            # 272707 (nod_bbox; 4 corrupted lines fixed)
    "$DATA/11_nov_2026_segmed_nodule_bbox_single_target_ps3_training.json"         # 180946 (nod_single; 1 question/scan; ps3_boxes)
    "$DATA/06_nov_2026_qct_lnms_nodule_count_shuffled_training.json"               # 31629  (qct_nod)
    "$DATA/11_nov_2026_qct_lnms_nodule_single_target_ps3_training.json"            # 98647  (qct_single; ps3_boxes)
    "$DATA/06_nov_2026_omnict_anatomy_localization_count_shuffled_training.json"   # 187476 (anat_loc)
    "$DATA/06_nov_2026_pe_multiturn_count_shuffled_training.json"                  # 132    (pe; volumes on /mnt/ssd/karthikeyan)
    # NOT in this run (05_Nov set): cac_json_reordered_train_06oct2026, segmed_anatomy_grounded_abnormality_train_08sep2026,
    #   omnict_label_bbox_multiturn_train_29sep2026, omnict_region_findings_qa_train_29sep2026
)
# 11-Nov: verify WARM on THIS node (qure8 reads of nas71 flip bits -> copies/checks made there are not trustworthy)
WARM_REF=/cache/fast_data_nas71/janhavi/vlm_ckpts/06_Nov_qwen3_5_2b_ct_grounding_attn/v2-20261106-162305/checkpoint-4500
python examples/train/liger/preflight_warm_check.py "$WARM" "$WARM_REF"
swift sft \
    --model "$WARM" \
    --run_name '11_Nov_qwen3_5_2b_ct_grounding_ps3boxes_lr1e5' \
    --vision_3d_model "$MODEL" \
    --vision_3d_trust_remote_code false \
    --vision_3d_max_tokens 12000 \
    --vision_3d_resampler none \
    --vision_3d_patch_init tile \
    --vision_3d_sta true \
    --vision_3d_sta_window 5 \
    --vision_3d_slowfast true \
    --vision_3d_fast_grid 16,8,8 \
    --vision_3d_fast_pool avgmax \
    --vision_3d_crossattn_every_n 2 \
    --vision_3d_slow_max_tokens "$SLOW_MAX_TOKENS" \
    "${GROUNDING_ARGS[@]}" \
    --vision_3d_rankreg_lambda 0.5 \
    --vision_3d_rankreg_var_w 1.0 \
    --vision_3d_rankreg_cov_w 1.0 \
    --vision_3d_rankreg_gamma 1.0 \
    --vision_3d_rankreg_max_tokens 2048 \
    --vision_3d_rankreg_fast_lambda 0.5 \
    --vision_3d_proj_ortho_lambda 0.5 \
    --vision_3d_proj_fast_wd 5e-6 \
    --vision_3d_proj_fast_init orthogonal \
    --vision_3d_proj_zero_init true \
    --vision_3d_split_lr_groups true \
    --vision_3d_vit_freeze_steps 0 \
    --log_collapse_metrics true \
    --log_train_acc true \
    --template qwen2_5_vl_ct \
    --ct_windows "$CT_WINDOWS" \
    --ct_window_base full_range \
    --ct_augment false \
    --ct_load_dtype bfloat16 \
    --ct_normalize standardize \
    --tuner_type full \
    --dataset "${DATASET_PATHS[@]}" \
    --dataset_shuffle true \
    --load_from_cache_file true \
    --split_dataset_ratio 0.0005 \
    --torch_dtype bfloat16 \
    --fp16 false --bf16 true \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --gradient_checkpointing true \
    --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
    --learning_rate 1e-5 \
    --vit_lr 1e-5 \
    --aligner_lr 1e-4 \
    --freeze_llm false \
    --freeze_vit true \
    --freeze_aligner true \
    --trainable_parameters visual_3d \
    --num_train_epochs 1 \
    --max_length 18000 \
    --warmup_ratio 0.05 \
    --eval_steps 300 \
    --save_steps 100 \
    --logging_steps 5 \
    --save_total_limit 6 \
    --save_only_model false \
    --dataloader_num_workers 4 \
    --dataloader_persistent_workers true \
    --dataloader_prefetch_factor 2 \
    --dataloader_pin_memory false \
    --dataset_num_proc 16 \
    --system 'You are a helpful medical assistant.' \
    --deepspeed "$DS_CONFIG" \
    --attn_impl flash_attention_2 \
    --use_hf true \
    --use_liger_kernel true \
    --report_to tensorboard \
    --group_by_length false \
    --padding_free false \
    --packing false \
    --ddp_find_unused_parameters true \
    ${RESUME:+--resume_from_checkpoint "$RESUME"} \
    --output_dir "$OUTPUT_DIR"
