# 3D vision encoder (CT volumes) for ms-swift

## Architecture at a glance (current CT VLM, Qwen3.5-2B slow-fast)

```
CT volume (HU) ─► 11-channel windowing ─► per-scan standardize ─► smart-resize (≤12k tokens)
      │
      ▼
visual_3d.encoder  = a 2nd copy of the Qwen3.5 ViT (24 blocks), Conv3d patch embed (11 ch, tile-init)
                     + STA temporal attention in every block (1D z-RoPE, ±5-slab window)
      │  post-merger tokens (2048-d, one per 2×2 merged patch per 2-slice slab)
      ├──► FAST: 3D avg+max pool to a fixed 16×8×8 grid ─► proj_fast ─► (05-Nov) RMS-norm to text scale
      │          ─► 1024 tokens in the <video> slot, each at its (z, y, x) grid position in M-RoPE
      ├──► SLOW: all tokens (≤12k) ─► cross-attention K/V on LLM layers 3, 11, 19
      └──► PS3 (opt-in): selection head picks K=16 regions ─► native-HU crops, encoded by the same tower
              ├─► appended to the SLOW K/V (K × 288 tokens)
              └─► (opt-in, --vision_3d_ps3_inline) also spliced into <video> after the fast tokens:
                    (05-Nov) own crop projector + RMS-norm + visible position embedding
                    (06-Nov) M-RoPE position = the crop's TRUE place in the fast grid's frame
                                                                       │
Qwen3.5-2B LLM (24 layers, hybrid linear/full attention) ◄─────────────┘
      │  (06-Nov, training) grounding attention loss: at every coordinate digit, the full-attention layers
      │  (3, 7, 11, 15, 19, 23) are pushed to look at the visual tokens inside the GT box
      │  final hidden state at each `"bbox_3d": [`
      └──► box head (opt-in): pointer attention over SLOW + PS3 tokens ─► 3D box (replaces the text digits)

(06-Nov, inference) two-pass zoom: generate once ─► put the crops on the pass-1 box centres ─► generate again
```

- **Two vision towers.** `model.visual` is the host's own 2D ViT + merger, used only for 2D images. It is
**frozen** (`--freeze_vit true --freeze_aligner true`), and on batches with no images its dummy
forward is skipped. `model.visual_3d` is a *separate* copy of the same Qwen3.5 ViT, loaded through
`--vision_3d_model Qwen/Qwen3.5-2B` and fully trainable. CT volumes go only through `visual_3d`.
- **What trains.** The LLM (2e-5), the pretrained 3D ViT blocks (`--vit_lr` 2e-5, which also covers
the STA temporal attention nested inside them), and the newly added 3D parts (patch embed, `proj`,
`proj_fast`, PS3 selection head, box head) at a 10× higher `--aligner_lr` (2e-4). Two exceptions train at
`--vit_lr` because they write straight into the LLM: the cross-attention blocks in `zero_out` gate mode, and
`ps3_inline_pos`. The 2D tower and its merger stay frozen.
- **Token budget.** Each volume adds only **1024 fast tokens** to the LLM sequence, whatever its
size. The full-resolution detail (up to 12k slow tokens) reaches the LLM only through cross-attention.
With `--vision_3d_ps3_inline` the K PS3 crops are added to the sequence too (+K × 288 tokens; +4608 at K=16).
- The whole 3D architecture is recorded in `config.json → vision_3d_config` and rebuilt on reload.
The saved `visual_3d.*` weights are encoder 441, cross_blocks 21, proj 4 and proj_fast 4 tensors, plus,
only when the matching option is on: `cross_blocks.*.k_pos/v_pos` (position tags), `cross_blocks.*.kv_norm`
(`zero_out` gate), `ps3_sel_head.*` / `ps3_injector.*` (PS3), `ps3_inline_pos.*` (inline crops) and
`box_head.*` (box head).

## Implemented architecture changes (why / where)

Most of these are opt-in flags whose default reproduces the earlier behaviour. The values shown are
the ones used by the production 2B runs (`examples/train/liger/6_oct_*`, `27_oct_*`, and for grounding
`2_nov_*`, `04_Nov_*`, `05_Nov_*` and `06_Nov_*`). The 05-Nov and 06-Nov grounding changes, including the
two-pass zoom, are explained step by step in [Grounding in the LLM itself (05-Nov and 06-Nov)](#grounding-in-the-llm-itself-05-nov-and-06-nov).

**Input / preprocessing (template + `swift/utils/ct_*`)**

- **Multi-window channels** (`--ct_windows` 10 windows + `full_range` base = 11 channels). A single HU
window throws away contrast in other tissues, so each clinical window (lung, mediastinum, bone, …)
becomes its own input channel, giving the encoder lung, soft-tissue and bone views at once.
- **Per-scan standardization** (`--ct_normalize standardize`). Windowed [0,1] inputs (mean ≈0.15)
were small enough that the patch-embed bias dominated. The encoder then produced the same features
for every input, which was the root cause of zero grounding in the 09_sep run. Each channel is now
z-scored over its own scan before the encoder.
- **Variable resolution** (`--ct_volume_size` unset, `--vision_3d_max_tokens 12000`). Volumes keep
roughly their native shape up to the token cap, instead of being squashed to a fixed cube (see the
section below).
- **bf16 volume loading** (`--ct_load_dtype bfloat16`). Halves host RAM and host-to-GPU transfer.
All windowing math still runs in fp32.

**3D encoder (`swift/model/vision_3d/`)**

- **Conv3d patch embed with tile warm start** (`conv_inflate.py`, `--vision_3d_patch_init tile`). The
2D patch conv is inflated to 3D (2-slice temporal patch). Because the input now has 11 channels
instead of RGB's 3, the conv must be reinitialised. A random init fed the pretrained blocks
out-of-distribution features for thousands of steps. `tile` initialises the 11 channels from the
pretrained RGB filters instead, so the ViT is useful from step 0.
- **Spatial-Temporal Attention + temporal RoPE** (`sta.py`, `--vision_3d_sta true
--vision_3d_sta_window 5`). The Qwen ViT only attends within one slab and has only 2D (H,W)
positions, so it can't relate slices to each other. STA adds a z-axis self-attention in every block,
between spatial attention and the MLP, with:
  - its **own 1D RoPE over the slab index** (z position);
  - 4 heads;
  - a ±5-slab band window, so it models local z continuity without full-volume attention.
  The output projection is zero-initialised, so the tower starts out identical to the pretrained one.
  See the STA section below.
- **Batched volume encoding** (`qwen_vl.py`). All volumes in a micro-batch go through one tower
forward, kept separate by `cu_seqlens`. This is exact for Qwen3/3.5 towers, which have no window
attention.

**Slow-fast bridge into the LLM (`slowfast.py`, `backbone.py`, `volume_mixin.py`)**

- **Why.** Feeding all ~12k tokens per volume into the LLM sequence was too slow and memory-heavy,
and mean-pooling to a small count blurred out small findings.
- **Fast path** (`--vision_3d_fast_grid 16,8,8 --vision_3d_fast_pool avgmax`). The encoder tokens are
3D adaptive-pooled to a fixed 16×8×8 grid, giving 1024 tokens. avg and max pooling are concatenated
so that a single-slice finding's peak survives the pooling. A separate projector, `proj_fast`, maps
the 4096-d concatenation into the LLM, and its output fills the `<video>` placeholder.
- **Slow path** (`--vision_3d_crossattn_every_n 2 --vision_3d_slow_max_tokens 12000`). The full token
set becomes K/V for a **gated cross-attention block** (`LLMCrossAttnBlock`: GQA, SDPA) on every 2nd
full-attention LLM layer (3, 11, 19). It starts as the identity in either gate mode
(`--vision_3d_crossattn_gate_mode`):
  - `tanh` (default, the original): output × `tanh(gate)`, gate zero-initialised. This gate never opened in
  any run (see "Fix 1" below).
  - `zero_out`: output × `(1 + gate)` with a zero-initialised `o_proj`, a LayerNorm on the slow K/V and a
  parameter-free LayerNorm before `o_proj`.
  - The blocks attach through forward hooks and are stored under `visual_3d.cross_blocks`, so the LLM's
  own weights keep their names and checkpoints resume normally.
  - Samples with no volume get an all-masked dummy, so the blocks contribute 0 but stay in the graph
  (safe under DDP and ZeRO).
- **LLM positions for volumes.** Each volume gets a synthetic `video_grid_thw = [1, 2, 2N]`, which
makes the LLM's M-RoPE assign exactly N positions to its N fast tokens. This works for any
per-volume token count.

**Collapse prevention (encoder / projectors + `seq2seq_trainer.py`)**

Two collapses were observed:

- the encoder output became input-independent;
- the fast `<video>` tokens collapsed to rank ≈1 while the pre-projector encoder tokens stayed high-rank.

The fixes:

- **VICReg rank regularisation** on the pre-projector encoder tokens (`--vision_3d_rankreg_lambda 1`)
and on the post-projector fast tokens (`--vision_3d_rankreg_fast_lambda 1`). The variance term keeps
each dimension's std up; the covariance term decorrelates dimensions.
- `**proj_fast` conditioning.**
  - Orthogonal output init (`--vision_3d_proj_fast_init orthogonal`) gives a full-rank start.
  - An orthogonality penalty ‖WᵀW−I‖ (`--vision_3d_proj_ortho_lambda 1`).
  - Small L2 on the weights (`--vision_3d_proj_fast_wd 1e-5`) to stop their norm blowing up.
- **Zero-init `proj` output** (`--vision_3d_proj_zero_init`). No gradient hits the pretrained tower
through the projector at step 0.
- **Split learning rates** (`--vision_3d_split_lr_groups`). The new parts (patch embed, proj,
proj_fast, PS3 selection head / injector, box head, and the cross_blocks in `tanh` gate mode) go in the
`aligner` group (high LR); the pretrained blocks stay in the `vit` group (low LR). The `zero_out`
cross_blocks and `ps3_inline_pos` stay at `--vit_lr`: both write into the LLM with nothing to damp a large
first step.
- **Optional:**
  - ViT warmup-freeze: freeze the encoder blocks for the first N steps (`--vision_3d_vit_freeze_steps`;
  used in 30_sep, 0 in current runs).
  - An auxiliary ML-Decoder multi-label head on the encoder tokens, trained with asymmetric loss
  (`ml_decoder.py`, `--vision_3d_aux_mldecoder_lambda`; implemented, off in current runs).
- **Monitoring.** `--log_collapse_metrics` logs the effective rank and top-singular-value fraction of
the pre-projector and fast tokens.

**LLM vocabulary**

- **Tool-calling special tokens** (`--new_special_tokens tools_tokens.txt`, 293 tokens: finding tags,
`<*_TOOL>` wrappers, `<ANSWER>`, `|<ASP>|`). These grow the tied embedding/lm_head 248320 → 248448,
with new rows mean-initialised. This changes tensor shapes, so a run that adds tokens must
**warm-start** (`--model <ckpt>`) rather than `--resume_from_checkpoint`. The tokens are not stripped
when decoding. CT volumes themselves still use the existing `<video>` token.

**Training objective & logging (`seq2seq_trainer.py`, `mixin.py`, `dataset/ct_channels.py`)**

- **Final hidden-state capture.** A hook on the last decoder layer stores its output and applies the
final norm. The features below use it instead of `output_hidden_states`, which would force Liger to
materialise full-vocabulary logits and run out of memory. At eval, `skip_logits` is forced so Liger
keeps using the fused loss.
- **Presence-weighted CE** (`--presence_ce_w_true 6 --presence_ce_channel cls_json`). On the cls_json
roll-call, the loss on each `"presence": true` token is weighted 6× (`false` stays 1×), so missing a
real finding costs the most. The true/false token ids are derived from the live tokenizer.
- **Per-dataset loss channels** (`CT_DATASET_CHANNELS=1`, `ct_channels.py`). Each dataset is tagged by
filename, and the loss is logged per dataset as `loss/<channel>` and `eval_loss/<channel>`.
- **Teacher-forced per-tag AUROC** (`--eval_cls_auc`). P(true) at every presence slot is pooled
across ranks, giving macro, micro and prevalence-weighted AUROC plus a per-tag CSV. Eval dataloaders
use `drop_last=False` so no val rows are dropped.
  > Known issue: a second `evaluate()` override later in `Seq2SeqTrainer` shadows the one that calls
  > `_cls_auc_compute_and_log`, so these metrics are currently **not logged**. Use
  > `eval_cls_auroc.py` on checkpoints until it is fixed.
- **Train token accuracy under Liger** (`--log_train_acc`). Computed on logging steps from the
captured hidden state.
- **Grounding metrics** (train and eval, logged only when the feature is on):
  - `xattn_out_norm/<block>`: ‖gate scale × `o_proj`‖ per cross-attention block. About 0 means the slow path
  is closed (the tanh runs sat at ~1e-4).
  - `box_head_loss`, `box_head_iou`, `box_head_attn_in` (share of the head's attention inside the GT box),
  `box_head_centre_err`, pooled over all box datasets.
  - `box_iou/<channel>` and `box_attn_in/<channel>` per dataset channel. Use these, since the pooled numbers
  are dominated by large anatomy boxes. A logging window with no boxes of a channel shows 0.
  - `ps3_sel_loss`, `ps3_sel_recall` (PS3).
- **Auxiliary losses scale with gradient accumulation.** The trainer adds every auxiliary loss (box head,
PS3 selection, rank-reg, `proj_fast` orthogonality / weight decay) once per micro-batch, while the LM loss is
normalised over the whole accumulated batch. So the effective weight of each auxiliary lambda relative to the
LM loss is `lambda × gradient_accumulation_steps`. When you change accumulation (for example 8 → 4 GPUs),
rescale the lambdas to keep the run equivalent; the `04_Nov_*_4gpu` / `*_8gpu` configs show the arithmetic.

**Grounding (opt-in, all off by default; design in `GROUNDING_3D.md`, tests in
`tests/vision_3d/test_grounding_3d.py`, `test_fix1_box_head.py` and `test_ps3_inline.py`, toggles in
`examples/train/liger/30_oct_qwen3_5_2b_ct_grounding_fullft.sh` and the `04_Nov_qwen3_5_2b_ct_grounding_*` configs)**

These were added because finding boxes (nodule, disease, CAC) never trained above zero IoU while anatomy
boxes did. Each one is recorded in `vision_3d_config`, so a checkpoint trained with it reloads with it.

- **3D positions for fast tokens** (`--vision_3d_fast_rope_3d`). Without it, the 1024 fast tokens get
positions 0…1023 along one axis, so the LLM can't tell that they form a 16×8×8 grid. With it, the
template emits `video_grid_thw = [Tf, 2Hf, 2Wf]` and each token gets its (z, y, x) position. Qwen3.5's own
`get_rope_index` would split this grid into separate frames, so `volume_rope.py` overrides it on the
model instance; images and text keep their usual positions.
- **In-plane-first resize** (`--ct_inplane_tokens 16`, template). The default resize shrinks all three
axes by the same factor, so a 600-slice scan ends up with 64 px tokens in-plane. This setting keeps up to
16 tokens per side in-plane (512 px, never upsampled) and gives the remaining budget to z
(`smart_resize_dims`).
- **Position tags on the slow tokens** (`--vision_3d_crossattn_pos`, `slowfast.py`). Before, the slow
tokens had no absolute slice position, and their in-plane position was only implicit. Now each slow token,
including PS3 crops, carries its (z, y, x) as a fraction of the volume. This is added to its cross-attention
key (so the LLM can look up by location) and value (so what it reads back includes where it looked)
through two new zero-initialised layers. Behaviour is unchanged at the start, and old checkpoints load.
- **Fast-grid override** (`--vision_3d_fast_grid_override 8,11,11`). Without it, a warm-start always
uses the checkpoint's saved fast grid. `proj_fast` has the same shape for any grid, so weights load
unchanged.
- **Selective high-res crops, PS3-style** (`--vision_3d_ps3`, `ps3.py`, `backbone._ps3_forward`). Slow
tokens are 37–64 px across, but a nodule is about 6 px. With this on:
  - A selection head on the low-res slow tokens scores where to zoom. It is trained with a focal loss
    (`--vision_3d_ps3_sel_lambda`) against the finding boxes parsed from the answer (`ct_boxes.py`);
    anatomy boxes are excluded.
  - Each volume gets a fixed K regions, so every GPU runs the same work: ground-truth-centred ones plus
    the top predicted ones and random ones in training, and only predicted ones at inference.
  - Each region is cut from the native int16 HU volume, which the loader now also returns, and windowed
    and standardised with the low-res volume's own statistics.
  - It is upsampled `zoom`× in-plane and encoded by the same `visual_3d.encoder`. The encoder receives
    position ids and position-embedding weights computed for the crop's place in the full volume, so
    each crop is positioned consistently with the rest of the scan.
  - The crop tokens are appended to that volume's slow tokens. The slow-token cap is raised by K×crop
    tokens, so crops are never truncated.
  - Optional `--vision_3d_ps3_inject_layers` (phase 2): at those vision blocks, crop tokens also attend
    to a pooled, detached copy of the matching low-res slab through a zero-initialised gate.
  - Logged as `ps3_sel_loss` and `ps3_sel_recall`. Incompatible with `--ct_augment`; transformers
    backend only.
- **STA grid as a forward kwarg** (`sta.py`). The STA blocks now also receive `grid_thw` as a forward
argument. Before, gradient checkpointing could recompute the first of two tower calls in one step using
the second call's grid, which PS3 triggers. Outputs are identical when the tower runs once per step.
- **PS3 training-crop mix** (`--vision_3d_ps3_gt_frac`, default 0.5). The share of the K crops centred on GT
boxes during training. Inference only ever has predicted crops, so a lower value (0.25 in the 04_Nov runs)
narrows the train/test gap and stops the head relying on "where the crops are" as a location hint. Training
only; recorded in `vision_3d_config.ps3.gt_frac`.

**Fix 1: a cross-attention that can open** (`--vision_3d_crossattn_gate_mode zero_out`, `slowfast.py`)

- **Why.** In every slow-fast checkpoint (6_oct to 30_oct) `|tanh(gate)|` stayed at 1e-4 to 8e-4, so the slow
tokens, PS3 crops and position tags had no effect. The loss is minimal at gate 0 in both directions, and
the q/k/v/o gradients are scaled by `tanh(gate)`, so the gate could not escape. Full-resolution detail never
reached the LLM; the fast 16×8×8 grid alone caps nodule IoU at about 0.01.
- **What.** `out = h + (1 + gate) · o_proj(o_norm(attn(q, kv_norm(slow_kv))))` with `o_proj` zero-initialised:
identity at step 0, but the gradient into q/k/v/o is not scaled down.
- **Required stabilisers.** Without `kv_norm` / `o_norm` and at the aligner LR, the first Adam step on the
zero `o_proj` destroyed the LM (loss 0.6 → 11). So in `zero_out` mode the blocks train at `--vit_lr`.
- **Warm start from a tanh checkpoint** (`--vision_3d_crossattn_reinit auto`). The tanh-era block weights are
noise-drifted, so they are re-initialised on load. `auto` does this only when the new mode is `zero_out`,
the checkpoint's saved mode is not, and block weights were actually loaded; a `zero_out` checkpoint is never
re-initialised. `true` / `false` force it.
- Check that it is working with `xattn_out_norm/*`: it should rise from 0 and stay clearly above it.

**Box head: coordinates from a dedicated head, not text digits** (`--vision_3d_box_head`, `box_head.py`)

- **Why.** The LLM writes each coordinate as digit tokens trained with cross-entropy, which carries almost no
distance information ("513" vs "512" costs about as much as "900"). The text learns typical coordinates,
not per-scan ones.
- **Query.** The LLM's final hidden state (after the final norm) at the token holding the `[` of each
`"bbox_3d": [`. At that point the label and preceding text are written, the digits are not. The template
finds these positions (`_stash_box_queries`, from the labels in training), and a hook on the last decoder
layer stores its raw output. The final norm is applied later, outside the gradient-checkpointed layer, which
would otherwise raise a `CheckpointError`.
- **Keys / values.** The slow tokens plus PS3 crop tokens of that volume, each with its (z, y, x) and
half-extent. Positions enter as 51-d Fourier features (raw coords + sin/cos at 8 frequencies per axis).
- **Head** (`BoxHead`, ~3.7M params at dim 512 / 8 heads). One multi-head cross-attention:
  - centre = attention-weighted centroid of the token positions + a bounded offset (±0.25 of the volume);
  - size = sigmoid, initialised to 3% per axis;
  - output: a box in `[z0, z1, x0, y0, x1, y1]`, 0–1 (×1000 when written to text).
- **Loss per box:** `5·L1(centre, size) + 2·(1 − GIoU3D) + attn_lambda · −log(attention mass on tokens inside the
GT box)`, averaged over boxes, × `--vision_3d_box_head_lambda`. The last term gives the head a direct "look
here" signal before the box overlaps at all. Every step includes `0 · Σ params`, so all ranks use the same
parameters (DDP / ZeRO safe). `--vision_3d_box_head_exclude_channels` drops datasets from the head's loss.
- **Order-free matching** (`--vision_3d_box_head_match hungarian`). With `order`, box query k is trained on the
k-th GT box. SegMed lists same-label nodules in random order, so a query cannot know which nodule it refers
to: box-head IoU was 0.072 on single-nodule studies vs 0.007 on multi-nodule ones. `hungarian` re-assigns
targets among same-label boxes of the same assistant turn by minimum-cost matching (DETR-style); labels are
read from the text (`"label"` after the array, or the enclosing key such as CAC's `"RCA"`). For shuffled lists
use `hungarian_any` (06-Nov), which matches across all boxes of the answer regardless of label; see
[§6 of the 06-Nov changes](#6-box-head-matching-across-labels---vision_3d_box_head_match-hungarian_any).
- **Inference.** The text still decides what to box and how many boxes. `refine_response_boxes` then re-reads
the generated answer teacher-forced and replaces each array's digits with the head's box (see Inference).
- **Weight.** The head loss starts around 13 vs about 1 for the LM, so keep the effective lambda around 0.2.
That is 0.05 at gradient accumulation 4 (see "Auxiliary losses scale with gradient accumulation").

**PS3 crops in the LLM sequence** (`--vision_3d_ps3_inline`, option D)

- **Why.** The box head can localise, but the LLM itself still cannot: its own sequence holds only the 16×8×8
fast grid, and fine detail reaches it only through 3 cross-attention layers. 2D VLMs ground well because
the fine tokens are in the sequence with their positions.
- **What.** Each volume's K crop encodings (each 8×6×6 = 288 tokens at the 16,96,96 / zoom 2 setting) are
spliced into `<video>` right after the 1024 fast tokens. They stay in the cross-attention K/V too.
  - Embedding: the trained `proj_fast` applied to `[token, token]` (a single token's avg == max), plus a
  zero-initialised `ps3_inline_pos` projection of its exact (z, y, x) Fourier features. Trains at `--vit_lr`.
  - Rotary positions: which region a crop shows is decided inside the forward pass, after position ids are
  built. So each crop gets a fixed 3D lattice slot after the fast grid (`volume_rope.crop_lattice_position_ids`,
  crop k at `start + k · max(t, h, w)`), and its true volume location comes from the embedding. Text resumes
  after the crop slots. A `<video>` group whose length does not match the declared layout raises an error.
  - The template expands `<video>` to `fast_count + K·t·h·w`; the layout comes from `--vision_3d_ps3_k/_crop/_zoom`
  and the encoder geometry (`TemplateArguments._ps3_inline_layout`) and must equal the backbone's.
- **Cost.** About +10% step time and +0.5 GiB at batch 1 on L40S. Sequences grow about 3×, so the
04_Nov inline configs use 2 scans per GPU (with accumulation doubled and auxiliary lambdas rescaled).
- Requires `--vision_3d_ps3`. Works with `--vision_3d_fast_rope_3d` (crop lattices) or without it (1D ramp).

**Box-list data with a fixed order** (`data_preparation/ct_vlm/build_bbox_reordered_04_Nov.py`)

- Writes `*_04_Nov2026_bbox_reordered.json` copies of the SegMed nodule-box and PE training files with each
answer's boxes sorted by centre (z, then y, then x). The source files are never modified, and the script
checks that each answer keeps exactly the same boxes and labels.
- A fixed order gives every list position a meaning for both the text (when to stop) and the box head.
Anatomy, CAC and region-QA boxes already carry one distinct label each, so they need no reordering.
- Superseded on 06-Nov by count-first answers with **shuffled** box order (see §7 below): with a fixed order the
model learned to sweep z instead of looking at the image.

## Grounding in the LLM itself (05-Nov and 06-Nov)

Everything above gets the right visual information *into* the model: fine crops, positions, a live
cross-attention. Up to 04-Nov, though, the LLM still did not *use* it when writing box coordinates. These
changes target that directly. Configs: `examples/train/liger/05_Nov_qwen3_5_2b_ct_grounding_cropfix_8gpu.sh`
and `06_Nov_qwen3_5_2b_ct_grounding_attn_8gpu.sh`. Tests: `tests/vision_3d/test_05nov_fixes.py` and
`test_06nov_grounding.py` (CPU, run directly with `python`). Every option is off by default, is saved in
`vision_3d_config` when on, and comes back on reload.

### What was wrong (the diagnosis that drove these changes)

The diagnosis scripts are `infer_eval/llm_crop_why.py` and `infer_eval/llm_grounding_deepdive.py`.

1. **The LLM ignored the inline crops.** Swapping the content of two crops changed the LLM's next-token
   distribution by KL ≈ 0.0007, which is essentially nothing.
2. **The visual embeddings were on the wrong scale.** Fast tokens entered the LLM with a norm of about 125 and
   crop tokens about 204, while text embeddings have a norm of about 0.67. The LLM's residual updates are
   sized for text. At visual positions they were therefore about 1e-4 (fast) to 1e-6 (crops) of the token
   itself, so the LLM could barely change or route that information, and gradients there were tiny.
3. **All crops looked the same.** Crop tokens went through `proj_fast([t, t])` (the fast projector expects an
   avg-and-max pair, so a single token was duplicated). That put every crop embedding on almost the same
   direction (pairwise cosine 0.97), so no query could prefer one crop over another.
4. **Crop positions were invisible.** The crop position embedding was zero-initialised and was still at norm
   about 0.2 next to content at about 204.
5. **The coordinate loss ignored distance.** Cross-entropy on a digit charges "900" the same as "201" when the
   answer is "200".
6. **(06-Nov, after the fixes above) The coordinate digits still looked at the wrong place.** Their attention
   on the visual tokens inside the GT box was at chance (0.029 vs 0.032 by chance) for both fast and crop
   tokens. The box head reached 63% in-box attention on the same tokens, because it gets a direct "attend
   inside the box" loss; next-token cross-entropy never rewards looking at the right place.
7. **(06-Nov) Crops sat in fixed rotary slots.** Crop k always had the same M-RoPE position whatever region it
   showed. Its rotary position said *which* crop it was, not *where* it was. Attention patterns that work by
   relative position, which is how LLM attention mostly finds things, could not connect a crop to the
   fast-grid region it zooms into.
8. **(06-Nov) Free generation looped.**
   - At 05_Nov checkpoint-800, 29% of answers ran out of tokens repeating boxes, with 9 duplicate boxes per
     answer on average.
   - The centre error was 191 (0–1000 scale), against 155 for always answering the dataset's median box.
   - The answers sorted boxes by z (the 04-Nov reordered data), so the model learned to step z
     upwards instead of finding the next finding.

### 05-Nov fixes: make the crops usable

**(a) Visual embeddings at text scale** (`--vision_3d_embed_norm`, `EmbedRMSNorm` in `slowfast.py`)

- Each fast token, and each inline crop token, is RMS-normalised and multiplied by a learned per-channel gain.
  The gain is initialised to the LLM's mean text-embedding RMS, measured when the model is built and saved as
  `vision_3d_config.embed_norm.rms` (0.0145 for Qwen3.5-2B, i.e. norm ≈ 0.66). `--vision_3d_embed_norm_rms`
  overrides it.
- Effect: a visual token now enters the residual stream at the same size as a word, so the LLM's attention
  and MLP updates move it as much as they move text, and gradients reach it at a normal scale.
- Computed in float32.

**(b) A dedicated crop projector** (`--vision_3d_ps3_crop_proj`, `CropProjector` in `slowfast.py`; requires
`--vision_3d_ps3_inline`)

- `crop token − running mean → LayerNorm → Linear → GELU → Linear`, replacing `proj_fast([t, t])`.
- The running mean is the cumulative average over the first 200 training forwards, then frozen. It is stored
  as a buffer, so a checkpoint carries it. Subtracting it removes the direction that all crop tokens share,
  which was what made them 0.97-cosine alike.
- Warm start: the first layer is folded from `proj_fast` (`W[:, :C] + W[:, C:]`, exactly what `proj_fast` did
  to a duplicated token). So the content directions start where they were, minus the shared mean.

**(c) Visible crop positions** (`--vision_3d_ps3_inline_pos scaled`; requires `--vision_3d_embed_norm`)

- The crop position embedding (a Linear on the token's (z, y, x) Fourier features) gets a normal, non-zero
  init. Its output is RMS-normalised with a gain at **half** the content scale.
- It trains at `--aligner_lr` (the `zero` mode trained at `--vit_lr`).
- Effect: from step 0 every crop token visibly carries its location, and the location can never drown
  the content.

**(d) Distance-aware digit loss** (`--coord_dist_loss_lambda 1.0`, `swift/utils/coord_loss.py`)

- Qwen tokenizers write every digit as its own token. For each GT digit inside a `"bbox_3d": [...]`, the loss
  is the **expected absolute value error** implied by the predicted distribution over the ten digit tokens
  (teacher-forced, so earlier digits are the GT's):

  ```
  loss_digit = (place / 100) · Σ_d p(d) · |d − d_gt|        place = 100, 10, 1 (1000 for a leading thousands digit)
  ```

  A hundreds digit off by 3 costs 3.0, a tens digit off by 3 costs 0.3.
- It is summed over digit tokens and divided by the same token count as the LM loss, so it behaves like an
  extra per-token loss and does **not** need rescaling with gradient accumulation.
- It also logs `coord_mae_tf`: the teacher-forced expected |error| per coordinate, on the 0–1000 scale.

**(e) Box-overlap loss on the LM's own coordinates** (`--coord_box_loss_lambda 5.0 --coord_box_loss giou`)

- Each coordinate's soft value (Σ place · E[digit]) gives a predicted box. The loss is `1 − GIoU` against the
  GT box (`dice` is also available).
- GIoU is used because it keeps a gradient when the boxes do not overlap; Dice and IoU do not.
- Normalised like (d): one box weighs as much as one token at lambda 1.
- Logged as `coord_box_loss` and `coord_box_giou_tf`.

**Result.** The crops became visible to the LLM: crop gradients and crop-swap KL rose, and crop embeddings
stopped being identical. The teacher-forced coordinate metrics improved, but free generation did not
(diagnosis items 6–8). Teacher-forced coordinate metrics turned out to be a misleading guide:
- once z0, x0 and y0 are written, z1, x1 and y1 are nearly determined by box size;
- earlier boxes are already in the context.

That led to the 06-Nov changes.

### 06-Nov changes: teach the LLM where to look

#### 1. Grounding attention loss (`--vision_3d_ground_attn_lambda`, `swift/model/vision_3d/ground_attn.py`)

**Idea.** The box head localises because it is told directly to attend inside the box. This applies the same
supervision **inside the LLM's own attention**, at the moment it writes each coordinate digit.

**Queries (which tokens are supervised).**

- The **coordinate queries** are, for every digit of every number in every `"bbox_3d": [...]` of the
  answer, the token *before* that digit. Its hidden state is what predicts the digit.
- They are found from the label tokens (`coord_query_targets`), so prompts and other text are never supervised.
- Only arrays with exactly 6 numbers are used. A float tail such as `.0` is skipped.
  `--vision_3d_ground_attn_numbers first3` supervises only z0, z1 and x0.
- At most `--vision_3d_ground_attn_max_queries` (64) queries per sample are kept. "Choice" queries (below) are
  always kept; the rest are a random subset.

**Keys (what it should look at).**

- The sample's **visual tokens in the LLM sequence**: the 1024 fast cells plus the 16 × 288 inline crop
  tokens.
- `visual_geometry` gives each one its centre (z, y, x) and half-extent in the volume, as 0–1 fractions.
- A visual token is **inside** if its extent overlaps the target box (`overlap_mask`).

**Target box per query** (`--vision_3d_ground_attn_target`)

- `own`: the box of the array the digit belongs to.
- `remaining` (default, **anti-loop**). Take the boxes of the same answer that are not yet written (this one or
  a later one). Keep those whose numbers match everything already written in this array, including the
  digits of the current number so far. The target is the **union** of what is left.
  - At the very first digit of a new box (the first digit of z0), the target is every finding not yet boxed and
    **never one already written**. This is exactly the decision point where the model used to loop back to a
    box it had already written.
  - As soon as the written prefix identifies one box, the target narrows to that box.
  - A query with more than one candidate is a **choice** query.
  - This target is order-free, which the shuffled lists need: with shuffled order, "the k-th box" has no fixed
    meaning.

**Loss**, per supervised full-attention layer `l` and query `q` (`ground_attn_terms`):

```
r_h   = Σ_{k ∈ IN} a_h(q,k) / Σ_{k ∈ VIS} a_h(q,k)                share of head h's VISUAL attention inside the box
L_in  = −log( mean_h r_h )                                          mean over heads in probability space
L_vis = relu( log(vis_floor) − log( mean_h Σ_{k ∈ VIS} a_h(q,k) ) ) hinge: don't stop looking at the image at all
loss  = mean over (layer, query) of  L_in + L_vis
```

- **The in-box share is computed within visual attention only.** The loss does not ask the digit to stop
  attending to text, such as the label or earlier numbers. It asks that whatever attention goes to the image
  goes to the right place.
- **The average over heads is taken in probability space** (log-sum-exp), not as a mean of per-head losses.
  So a few heads can specialise in localisation while the others keep their jobs. Requiring every head to
  look inside the box would damage the language model.
- **The visual-share floor** (`--vision_3d_ground_attn_vis_floor`, 0.02) is a hinge.
  - It is 0 when at least 2% of the digit's attention goes to visual tokens, and pushes up only below that.
  - Before training, digits spent about 1% of their attention on the image. A share loss alone can then be
    satisfied by a tiny, irrelevant amount of visual attention.
  - In the smoke test, a floor of 0.05 moved the visual share from 0.02 to 0.55. 0.02 was chosen as a gentler
    push.
- **Layers** (`--vision_3d_ground_attn_layers`): by default all 6 full-attention layers of Qwen3.5-2B, i.e.
  3, 7, 11, 15, 19 and 23. The other 18 are linear-attention layers, which have no softmax attention map to
  supervise.

**How it is computed.**

- `RopeQKCapture` wraps the modeling module's `apply_rotary_pos_emb`. During an armed forward it keeps the
  **post-RoPE** q and k of the chosen layers, with their autograd graph.
- The attention logits are recomputed only for the query rows, with the causal mask and padding mask
  applied.
- So the gradient flows into:
  - the LLM's q/k projections at the digit positions;
  - the k projections at the visual positions;
  - through those, the visual embeddings, the projectors and the 3D encoder.
- Nothing here has parameters.
- The template stashes the queries and arms the capture in `_post_encode` (`_stash_ground_attn`). The trainer
  adds the loss after the forward (`_add_ground_attn_loss`) and disarms the capture, so recomputation during
  backward (activation checkpointing) does not capture again.
- **Requires** `gradient_checkpointing_kwargs={"use_reentrant": false}`; otherwise the captured q/k have no
  gradient and a warning is logged.

**Weight.** It is added once per micro-batch, so the effective weight is `lambda × grad_accum` (see "Auxiliary
losses scale with gradient accumulation"). The 06_Nov config uses 0.0125 × 8 = 0.1 effective.

**Metrics**, train and eval, pooled and per dataset channel:
- `ground_attn_in`: the in-box share;
- `ground_attn_chance`: the share of visual tokens that are inside the box, i.e. what uniform attention would
  score;
- `ground_attn_vis`: the visual share;
- `ground_attn_loss`.

The number to watch is `ground_attn_in/<channel>` against `ground_attn_chance/<channel>`. For nodules, chance
is about 0.003.

**Observed** in the 06_Nov run (job 104558):
- `ground_attn_in/nod_bbox` was at chance (0.002) at step 10;
- 0.25 by step 100;
- 0.86 by step 4300.

These are teacher-forced numbers. The real test is free generation (§8).

#### 2. Crop tokens in the fast grid's rotary frame (`--vision_3d_ps3_inline_rope spatial`)

**Before** (`slot`, the original):
- crop k's 8×6×6 token lattice got the fixed M-RoPE slot `start + k · max(t, h, w)` after the fast grid;
- its real location in the volume was carried only by the added position embedding.

**Now** (`spatial`): every crop token gets the M-RoPE (t, h, w) position **where a fast cell at the same place in
the volume would be**. On an axis with n fast cells, cell i is centred at `(i + 0.5) / n` and has position
`start + i`. So a crop token at fraction c along that axis gets

```
pos = start + c · n − 0.5          (ground_attn.spatial_crop_positions)
```

This is fractional and lies between the fast cells it covers. For example, on the 8-cell x axis, a crop token
at x = 0.53 gets `start + 3.74`, between fast cells 3 and 4. Crop tokens are finer than fast cells, so many
crop tokens share the span of one fast cell, each at its own fractional position.

**Why it helps.**
- Attention in the LLM depends on relative rotary position. With `spatial`, a query that has learned to look
  at a region of the fast grid automatically scores the crop tokens of that same region similarly.
- What is learned on the fast grid now transfers to the crops, and the grounding attention loss trains both
  together.
- In `slot` mode, crop k was always "the same place" to rotary attention, whatever it showed.

**Implementation.**
- Crop locations are only known inside the encoder's forward pass, after position ids have been built. So the
  template rewrites them afterwards: `volume_mixin._spatial_crop_position_ids`, called from `_post_encode` in
  both training and generation.
- It replaces the crop rows of the 3 M-RoPE position rows with the float positions above. Text positions are
  untouched, so the rope deltas used during decoding stay valid.
- At generation prefill there are no 3D position ids yet. It computes them with the model's `get_rope_index`
  and stores the rope deltas on the model, so decode steps continue from the prefill's text positions.
- Fractional positions are fine because Qwen3.5's rotary embedding computes in float.
- The first batch logs the fast and crop position spans once (`vision_3d: spatial crop RoPE -> ...`).

#### 3. Fewer GT-centred crops in training (`--vision_3d_ps3_gt_frac 0.25`)

The 16 training crops per volume are made up as follows (`backbone._ps3_forward`, `ps3.propose_centers`):

| crops | how they are chosen |
| --- | --- |
| up to `K × gt_frac` = 4 | centred on randomly chosen GT finding boxes (at most one per selector token), jittered (§4) |
| `K / 4` = 4 | random positions (exploration) |
| the rest (≥ 8) | the selector's highest-scoring peaks, with 3D non-maximum suppression |

At inference all 16 are selector peaks (or, in pass 2 of the zoom, pass-1 centres first).

- **Why 0.25 and not 0.5.** With `spatial` positions (§2), a crop's rotary position *is* its location. At 0.5,
  half the crops were on the GT boxes during training, so "write the box where the crops are" became a
  shortcut that does not exist at inference.
- `gt_frac` does **not** train the selector. The selector's focal loss on the GT mask is independent of which
  crops are encoded. `gt_frac` sets how often the LLM sees crops containing the findings it must box, which is
  what the grounding attention loss on crop tokens needs.

#### 4. GT-crop jitter sized to the zoom's error (`--vision_3d_ps3_jitter 0.5`)

- Each GT-centred training crop is moved by a uniform random offset of up to ± `jitter × crop size` per axis.
  This is half a crop either way: about ± 0.75 of a 16×8×8 fast cell in-plane, for a 96-px crop.
- The default was 0.25.
- **Why.** In the two-pass zoom (§5), pass 2 centres crops on pass-1 predictions, which are off by roughly a
  fast cell. Training on equally off-centre crops teaches the LLM to find the finding *within* a crop rather
  than assume it sits at the centre. That makes training match what pass 2 sees.

#### 5. Two-pass zoom at inference (`backbone._ps3_forced_centers`, `ps3.forced_token_centers`)

**Idea.** Coarse to fine, like a radiologist zooming in:

1. **Pass 1** answers from the fast grid plus the selector's crops.
2. **Pass 2** asks the same question again, with crops placed on where pass 1 says the findings are.

It is inference only and adds no parameters.

**Step by step** (as in `infer_eval/eval_grounding_freegen.py --two_pass`):

1. **Pass 1.** Generate normally. The 16 crops are the selector's peaks.
2. **Pass-1 centres.**
   - Parse the boxes from the pass-1 answer and take their centres.
   - Drop duplicates and any centre within 40 (0–1000 scale, per axis) of one already kept.
   - Keep at most K. Convert to 0–1 `(z, y, x)`.
3. **Set the override** on the backbone, as a list with one entry per volume in the batch: an `(n, 3)` array of
   centres, or `None` to use the selector as usual.
4. **Pass 2.** Generate again with the **same prompt** (not a continuation of pass 1). In the backbone's
   inference branch (`self.training` is False):
   - `forced_token_centers` maps each centre to its selector-grid token, keeps the first centre per token, and
     caps the list at K;
   - those become the first crops, placed at their **exact** sub-token centres;
   - the remaining slots are filled with the selector's peaks under the usual non-maximum suppression, so
     every volume still gets exactly K crops.
5. **Clear the override** (`None`), always, also when generation fails (`try/finally`). Every visual forward
   reads it while it is set. During generation the encoder runs only at prefill, so one setting covers one
   `generate` call.

```python
bb = model.visual_3d
bb._ps3_forced_centers = [centres_vol0, None, ...]   # per volume: (n, 3) normalised (z, y, x), or None
try:
    outputs = engine.infer(requests, request_config)   # same prompts as pass 1
finally:
    bb._ps3_forced_centers = None
```

**Why it helps.**
- The selector's crops cover only 57–70% of GT boxes (`ps3_sel_recall` in training, `crop_recall` in the
  eval). The LLM's own pass-1 answer is a second, independent
  guess, and pass 2 gives each box it wrote full-resolution detail around it.
- With `spatial` positions (§2), those crops sit in the same rotary frame as the region the LLM pointed at in
  pass 1.
- With the jitter of §4, training has already shown it off-centre crops like these.

**Not to be confused with** the box-head refine (`refine_response_boxes`, under Inference). That re-reads an
answer teacher-forced and replaces the digits with the box head's output. The two can be combined: zoom
first, then refine.

**Observed**, 06_Nov checkpoint-4300, 100 SegMed nodule test scans:
- pass 2 improves on pass 1 by 1–2 points on every metric, e.g. predicted-box precision@0.1 0.53 → 0.60;
- it only helps where pass 1 wrote a box, so it cannot recover findings pass 1 missed.

#### 6. Box-head matching across labels (`--vision_3d_box_head_match hungarian_any`)

- `hungarian` (04-Nov) matches box-head targets among boxes **with the same label**. In the anatomy data every
  label is unique, so `hungarian` behaves like `order`.
- With shuffled lists whose label comes **after** the box, the head's query at `[` has not yet seen which organ
  is being written. "The k-th box" is then a random target.
- In run 104523 this dropped anatomy box-head IoU from 0.67 to 0.07.
- `hungarian_any` matches over **all** boxes of the answer, ignoring labels (the group key without its label
  part). Anatomy IoU went back to 0.61 at step 1 and 0.80 by step 4300.

#### 7. Data: count first, shuffled order, single-target questions (box format unchanged)

Files: `06_nov_2026_*_count_shuffled_*` and `*_single_target_*` under `ct_final_data/{train,test}`. Builder and
validator: `data_preparation/ct_vlm/build_count_shuffle_grounding.py`.

**Count first.** Answers start with `"N abnormalities:\n"` (or `"1 abnormality:\n"`) before the list.
- The model must commit to how many findings there are before it writes boxes.
- This gives a natural stop point. Inference does **not** truncate at the count; the eval only measures
  whether the model stops there (`stops_at_count`).

**Shuffled box order.** Removes the z-sweep shortcut (diagnosis item 8). It is why the grounding attention
loss uses the order-free `remaining` target and the box head uses `hungarian_any`.

**Single-target questions**, e.g. "Localize the largest nodule…", "…the smallest…", "…in the right upper lobe".
- These force the model to compare findings rather than list them.
- Their channels (`nod_single`, `qct_single`; rules in `dataset/ct_channels.py`) are in
  `--vision_3d_ps3_exclude_channels`. Their answers name only one of the scan's nodules, so supervising the
  selector with them would mark the other nodules as negatives.

**`ps3_boxes`: all of the scan's findings for PS3 (11-Nov).** A dataset row may carry an extra field,
`"ps3_boxes": [[z0, z1, x0, y0, x1, y1], ...]` (0–1000, always corners), listing **every** finding in the scan. It is
used only for PS3 and is never shown to the model.
- When it is present, it replaces the answer's boxes as the PS3 boxes for that row: it gives the selector's focal-loss
  targets and the pool for crops centred on true boxes. It also **overrides** `--vision_3d_ps3_exclude_channels` for
  that row. An empty list means "no findings".
- Rows without it, or from datasets without the column (they load as `None`), behave exactly as before.
- **Why:** single-target rows answer with one nodule. With the full list they can supervise the selector without
  false negatives. Their true-box crops then land on several nodules, so a crop's position does not reveal which one
  is the answer.
- **Code:** `'ps3_boxes'` is in `RowPreprocessor.standard_keys` (otherwise swift drops the column). It reaches the
  template as `inputs.extra_kwargs['ps3_boxes']`. `volume_mixin._load_ct_inputs` uses it via
  `ct_boxes.ps3_boxes_for_sample`.
- **Tests:** `tests/vision_3d/test_ps3_boxes_field.py`.

**Box format is unchanged:** `[z0, z1, x0, y0, x1, y1]`, 0–1000 integers, label after the box. Every checkpoint
was trained on it.
- `swift/utils/ct_boxes.py` has a `CT_BOX_FORMAT` environment variable (`corners` by default; `center` is
  parser support only) that every box consumer reads.
- Leave it unset for all existing checkpoints and data.

#### 8. Measuring it: free generation, not teacher forcing (`infer_eval/eval_grounding_freegen.py`)

Teacher-forced coordinate metrics overstate grounding: second corners follow from first corners, and earlier
boxes are in the context. Judge grounding by what the model **writes**. The script:

- Generates answers on held-out scans:
  - `--data segmed_abn`: the stratified 100 SegMed nodule test scans of the earlier box evals;
  - or any jsonl test file.
- `--two_pass` adds the zoom (§5). `--oracle_count` is a diagnostic: it prefills the GT count phrase and leaves
  the rest of the answer to free generation, separating "can't count" from "can't localise".
- Metrics per pass:
  - `centre_err_median`: median over GT boxes of the per-axis mean distance to the nearest predicted centre,
    0–1000. Compare it with `baseline_median_box_centre_err`, the same measure for always answering the
    dataset's median box.
  - `hit`: a predicted centre inside the GT box, with a 10-unit margin.
  - `recall@0.1/0.3` and `precision@0.1`, by 3D IoU.
  - `loop`: the answer did not close its list.
  - `dup` and `xy_distinct`.
  - `count_exact`, `count_abs_err` and `stops_at_count`.
  - `crop_recall`: the share of GT centres inside some crop.
- Writes `metrics.json` and a `results.json` that the box viewer (`viewer_app2.py`) can open:
  pass 1 = predicted, pass 2 = refined (blue).
- Batch script: `infer_eval/eval_grounding_freegen.sbatch` (1 L40S; env `CKPT`, `OUT`, `EXTRA`).

**Results so far** (100 SegMed scans, free generation):

| checkpoint | loop | precision@0.1 | recall@0.1 | hit | centre error (median-box baseline 155) |
| --- | --- | --- | --- | --- | --- |
| 05_Nov ck-800 | 29% | 0.01 | 0.004 | 0.9% | 191 |
| 06_Nov ck-4300, pass 1 | 0% | 0.53 | 0.11 | 17.5% | 157 |
| 06_Nov ck-4300, pass 2 (zoom) | 0% | 0.60 | 0.12 | 18.8% | 153 |

The boxes it writes are now mostly on real nodules. Recall is limited because the model usually announces a
count of 1–2 when scans have about 4.6 nodules (`count_exact` 0.12).

---

This fork adds an **optional secondary 3D vision encoder** to any multimodal LLM, so a VLM can consume
**3D CT volumes** alongside its normal 2D images. The 2D encoder is the VLM's built-in vision tower
(loaded with `--model`); the 3D encoder is a separate model you load with `--vision_3d_model`. CT
volumes ride the existing `<video>` token (no new special token) and are routed to the 3D encoder,
while images keep going to the 2D encoder.

- **Images** → `model.visual` (the host VLM's 2D tower)
- **CT volumes** (`<video>` pointing at a `.nii/.nii.gz/.npy/.npz/.safetensors`) → `model.visual_3d`
- Both can appear in the same sample; the absent modality is handled gracefully.

Supported 3D encoders (auto-detected from the model you pass):

- **Atlas / Pillar0** (`YalaLab/Pillar0-*`, `clip_multimodal_atlas`) — natively 3D.
- **Any Qwen2/2.5/3-VL vision tower** — Photon-style: the volume is patchified as a "video".
- **Any simple 3D CNN** encoder (tensor-in → features-out).

Supported host templates: `qwen2_5_vl_ct` (Qwen2.5-VL **and Qwen3.5**, which reuse this template) and
`qwen3_vl_ct` (Qwen3-VL). A common setup is a Qwen3.5-4B host whose **own** vision tower is loaded as the
3D encoder (`--vision_3d_model` = the same model) — the 2D and 3D encoders share an architecture but are
separate instances (the 3D one is trainable; the 2D one is typically frozen).

---

## New arguments

### 3D-encoder (model) arguments


| Argument                                                      | Default   | Description                                                                                                                                                                                                                                                                                     |
| ------------------------------------------------------------- | --------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--vision_3d_model`                                           | `None`    | Model id/path whose vision tower is used as the 3D backbone. `None` ⇒ feature off (behaves like upstream ms-swift). May be a full VLM (only its vision tower is extracted) or a dedicated 3D encoder (e.g. Pillar0).                                                                            |
| `--vision_3d_trust_remote_code`                               | `False`   | Pass `trust_remote_code=True` when loading the 3D encoder. Required for custom-code models such as `YalaLab/Pillar0-ChestCT`.                                                                                                                                                                   |
| `--vision_3d_module_path`                                     | `None`    | Explicit dotted attribute path to the vision tower inside the loaded model (overrides the arch registry / class-name heuristic), e.g. `visual` or `model.vision_model`.                                                                                                                         |
| `--vision_3d_inflate_weights`                                 | `True`    | When an extracted tower has a 2D `Conv2d` patch embed, replace it with a `Conv3d` and inflate the pretrained 2D weights across the new temporal axis (vs. random init).                                                                                                                         |
| `--vision_3d_max_tokens`                                      | `None`    | **Required for CT training.** Fixed mode: number of tokens each volume expands to (the adapter pools the encoder output to this many). Variable mode (see below): the **maximum** tokens allowed per volume (the smart-resize ceiling). Larger = richer 3D representation but longer sequences. |
| `--vision_3d_resampler`                                       | `none`    | Token aggregator: `none` = blind mean-pool to `max_tokens` + 2-layer MLP projector; `perceiver` = learned Perceiver resampler (latent queries cross-attend to the encoder tokens, emit exactly `max_tokens`). Perceiver is **incompatible with variable-resolution** (it is fixed-length).      |
| `--vision_3d_resampler_depth` / `--vision_3d_resampler_heads` | `2` / `8` | Perceiver cross-attention layers / heads (only used when `--vision_3d_resampler perceiver`).                                                                                                                                                                                                    |
| `--vision_3d_sta`                                             | `False`   | Inject **Spatial-Temporal Attention** (temporal/z-axis self-attention) into each Qwen-VL vision block. Off = feature disabled (identical to upstream). Qwen-VL 3D encoder only (Atlas is natively 3D). See the STA section below.                                                               |
| `--vision_3d_sta_num_temporal_heads`                          | `None`    | Temporal-attention heads. `None` ⇒ `round(spatial_heads × 0.25)` (4× fewer heads, same head_dim).                                                                                                                                                                                               |


### Grounding arguments (all opt-in; a reloaded checkpoint restores its saved values)

| Argument | Default | Description |
| --- | --- | --- |
| `--vision_3d_fast_rope_3d` | `False` | 3D (z, y, x) M-RoPE positions for the fast tokens. |
| `--ct_inplane_tokens` | `None` | In-plane-first resize: keep up to N tokens per side in-plane, give the rest of the budget to z. |
| `--vision_3d_fast_grid_override` | `None` | Fast grid to use instead of the warm-start checkpoint's saved one, e.g. `8,11,11`. |
| `--vision_3d_crossattn_pos` / `_n_freq` | `False` / `8` | (z, y, x) Fourier position tags on the slow cross-attention keys and values (zero-init). |
| `--vision_3d_crossattn_gate_mode` | `None` (= saved, else `tanh`) | `tanh` (original) or `zero_out` (Fix 1: zero-init `o_proj`, `(1 + gate)` scale, K/V and output norms, trains at `--vit_lr`). |
| `--vision_3d_crossattn_reinit` | `auto` | Re-initialise the cross-attention blocks on load: `auto` = only when warm-starting `zero_out` from a non-`zero_out` checkpoint; `true` / `false` force it. |
| `--vision_3d_ps3` | `False` | PS3 selective high-res crops appended to the slow K/V. Needs slow-fast and a Qwen-VL 3D encoder. |
| `--vision_3d_ps3_k` / `_crop` / `_zoom` | `8` / `16,96,96` / `2.0` | Crops per volume, native crop size (slices, px, px), in-plane upsampling. |
| `--vision_3d_ps3_inject_layers` | `''` | Phase 2: vision blocks where crop tokens also attend to the low-res slab. |
| `--vision_3d_ps3_sel_lambda` | `1.0` | Selection-head focal-loss weight (scales with gradient accumulation). |
| `--vision_3d_ps3_exclude_channels` | `anat_loc` | Dataset channels whose boxes do not supervise crop selection. |
| `--vision_3d_ps3_gt_frac` | `None` (= saved, else 0.5) | Share of the K training crops centred on GT boxes. |
| `--vision_3d_ps3_inline` | `None` (= saved, else off) | Also splice the K crops into the LLM sequence after the fast tokens (+K × 288 tokens). Requires `--vision_3d_ps3`. |
| `--vision_3d_box_head` | `False` | Build the pointer-attention box head (requires slow-fast). |
| `--vision_3d_box_head_dim` / `_heads` | `512` / `8` | Box-head width and attention heads. |
| `--vision_3d_box_head_lambda` | `1.0` | Weight of the box-head loss in the total loss (scales with gradient accumulation; keep the effective weight ≈0.2). |
| `--vision_3d_box_head_attn_lambda` | `1.0` | Weight of the attention-inside-GT-box term within the head loss. |
| `--vision_3d_box_head_exclude_channels` | `''` | Dataset channels whose boxes do not train the head. |
| `--vision_3d_box_head_match` | `order` | `order` = k-th query → k-th GT box; `hungarian` = minimum-cost matching among same-label boxes of the same answer; `hungarian_any` = matching among all boxes of the answer, label ignored (use for shuffled lists). |
| `--vision_3d_embed_norm` / `_rms` | `None` (= saved, else off) / measured | 05-Nov: RMS-normalise fast and inline crop embeddings to the text-embedding scale (learned per-channel gain; `_rms` defaults to the LLM's measured text RMS). |
| `--vision_3d_ps3_crop_proj` | `None` (= saved, else off) | 05-Nov: dedicated mean-centred crop projector (LayerNorm + MLP, folded from `proj_fast`). Requires `--vision_3d_ps3_inline`. |
| `--vision_3d_ps3_inline_pos` | `None` (= saved, else `zero`) | 05-Nov: `zero` = zero-init crop position embedding (original); `scaled` = normal init, RMS-normalised at half the content scale. `scaled` requires `--vision_3d_embed_norm`. |
| `--vision_3d_ps3_inline_rope` | `None` (= saved, else `slot`) | 06-Nov: `slot` = fixed per-crop rotary slots (original); `spatial` = each crop token at its true location in the fast grid's rotary frame. Requires `--vision_3d_ps3_inline`. |
| `--vision_3d_ps3_jitter` | `None` (= saved, else 0.25) | Random offset of GT-centred training crops, as a fraction of the crop size (06-Nov uses 0.5 to match the two-pass zoom's error). |
| `--coord_dist_loss_lambda` / `_channels` | `0` / `''` | 05-Nov: distance-aware loss on the LM's coordinate digits (expected \|value error\|, place-weighted). Normalised like the LM loss. |
| `--coord_box_loss_lambda` / `--coord_box_loss` | `0` / `dice` | 05-Nov: overlap loss on the box implied by the LM's soft digit values; `giou` keeps a gradient when boxes don't overlap. |
| `--vision_3d_ground_attn_lambda` | `0` (off) | 06-Nov: grounding attention loss weight (per micro-batch, so effective = lambda × grad accum). |
| `--vision_3d_ground_attn_target` | `remaining` | `remaining` = queries that choose the next box target all not-yet-written boxes (order-free, anti-loop); `own` = the array's own box. |
| `--vision_3d_ground_attn_vis_floor` | `0` (off) | Hinge keeping the coordinate digits' total visual-attention share above this value (06-Nov: 0.02). |
| `--vision_3d_ground_attn_layers` | `''` (all full-attention layers) | Decoder layers to supervise, e.g. `3,7,11,15,19,23`. |
| `--vision_3d_ground_attn_max_queries` | `64` | Coordinate queries per sample (choice queries always kept, the rest subsampled). |
| `--vision_3d_ground_attn_numbers` | `all` | `all` 6 numbers or `first3`. |
| `--vision_3d_ground_attn_channels` | `''` (all) | Dataset channels to supervise. |


### CT-volume (data / template) arguments


| Argument            | Default      | Description                                                                                                                                                                                                                                                        |
| ------------------- | ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `--template`        | —            | Use `qwen2_5_vl_ct` or `qwen3_vl_ct` to enable the CT template for the corresponding host.                                                                                                                                                                         |
| `--ct_windows`      | `[]`         | Anatomical HU windows added as extra channels (comma- or space-separated). Valid: `lung, mediastinum, abdomen, liver, bone, brain, subdural, stroke, temporal_bone, soft_tissue`. E.g. `--ct_windows lung,mediastinum,bone`.                                       |
| `--ct_window_base`  | `full_range` | Base channel prepended to `ct_windows`: `full_range` (= HU `[-1000,1000]`), `minmax` (per-volume min-max), or `none`.                                                                                                                                              |
| `--ct_volume_size`  | `None`       | Resize target `D,H,W` (each volume is trilinear-resized to this). **If unset ⇒ variable-resolution mode** (per-volume native-ish size, capped at `--vision_3d_max_tokens`) — see the Variable-resolution section. See also the encoder-specific constraints below. |
| `--ct_augment`      | `False`      | Enable Photon-style probabilistic volume augmentation during training (temporal/spatial shuffles, masking, noise, blackout).                                                                                                                                       |
| `--ct_augment_prob` | `0.15`       | Probability of applying an augmentation to a volume (when `--ct_augment` is on).                                                                                                                                                                                   |


**Channel count = 3D encoder input channels.** The number of channels produced is
`len(ct_windows) + (0 if ct_window_base==none else 1)`, and it must equal the 3D encoder's first-conv
`in_channels`. If they differ, the patch embed is **reinitialised** to the windowing channel count
(the rest of the encoder keeps its pretrained weights). To keep a pretrained patch embed, match the
window count to the encoder's native channels (Pillar0-ChestCT = **11**; Qwen-VL = **3**).

> **Patch-embed `in_channels` sync (Qwen towers):** a Qwen `*VisionPatchEmbed` stores `in_channels`
> as its **own attribute** and uses it to `view(-1, in_channels, tps, ps, ps)` the input *before* the conv.
> When the conv is reinitialised to N≠native channels, `ensure_conv3d_patch_embed` now also updates that
> parent attribute (`_sync_parent_in_channels`); otherwise the pre-conv reshape would split with the wrong
> channel count and raise a shape error at the first forward.

### Encoder-specific `--ct_volume_size` constraints

- **Atlas / Pillar0**: must be large enough to yield the checkpoint's fixed multiscale layout — use
**≥ `128,128,128`** (grid = D/8, H/8, W/4 must give the checkpoint's scale count). `attach` syncs the
encoder's expected size to `--ct_volume_size`.
- **Qwen-VL as the 3D encoder**: volume dims must be divisible — `T % temporal_patch_size == 0` and
`H, W % (patch_size * merge_size) == 0` (Qwen defaults ⇒ `H,W % 28` for 2.5-VL, `% 32` for 3-VL).

### Freezing the 3D encoder

`model.visual_3d` is a normal submodule (`model.visual_3d.encoder` + `model.visual_3d.proj`), so swift's
generic freezing args target it (there is no dedicated `--freeze_vision_3d`; `--freeze_vit` only freezes
the host's 2D tower):

```bash
--freeze_parameters visual_3d                 # freeze the whole 3D backbone (encoder + projector)
--freeze_parameters visual_3d.encoder         # freeze the pretrained 3D encoder, TRAIN the projector
--freeze_parameters visual_3d --trainable_parameters visual_3d.proj   # equivalent to the above
--freeze_parameters_regex '.*visual_3d\.encoder.*'                    # regex form
```

### Debugging

Set `VISION_3D_DEBUG=1` to log, from the live forward pass, each vision encoder's output shape and the
image/video token routing per batch (2D vs 3D, real vs dummy forward). Useful for verifying wiring.

---

## Variable-resolution CT volumes (per-volume token counts)

By default (`--ct_volume_size` set) every volume is resized to that fixed `D,H,W` and expands to exactly
`--vision_3d_max_tokens` tokens. **Omit `--ct_volume_size`** to switch to *variable resolution*: each
volume is smart-resized to a grid-divisible target **near its native shape**, capped so it yields **≤
`--vision_3d_max_tokens*`* tokens (so `max_tokens` becomes a per-volume ceiling, not a fixed budget).
Small volumes keep ~native detail; large ones are isotropically downscaled to fit the cap.

- **Qwen-VL 3D encoder only.** Atlas requires a fixed `--ct_volume_size` (its multiscale layout is
derived from a configured `image_size`); attach raises if you omit it for Atlas.
- **Incompatible with the Perceiver resampler** (it emits a fixed number of latents). Attach raises if
`--vision_3d_resampler != none` in variable mode. Use `--vision_3d_resampler none`.
- **Works for any Qwen tower, host-matched or not.** The patch geometry (`patch_size / temporal_patch_size / merge_size`) used to resize and to count tokens is read from the `**--vision_3d_model`'s own config**
(threaded onto the template), so it's correct even if the 3D encoder differs from the host (e.g. host
Qwen3.5 patch=16 + 3D encoder Qwen2.5-VL patch=14). Falls back to the host processor geometry only if
that config read fails.
- Consider `--padding_free true` / `--packing true`, since sequence lengths now vary across the batch.

Mechanics: the loader (`smart_resize_dims`) picks the target; the CT template computes each volume's real
token count and expands its `<video>` block accordingly (per-volume synthetic `grid_thw`), keeping the
volumes as a **list** (different sizes can't be stacked); the backbone projects the encoder's native
per-volume tokens with **no pooling / no resampler**. Verified: a list of differently-sized volumes
produces exactly `Σ per-volume token counts` embeddings.

## Spatial-Temporal Attention (STA): temporal / z-axis modeling

A Qwen-VL vision tower attends **only within each slice-group** (its `cu_seqlens` are per-frame) and its
RoPE + learned pos-embed are **2D (H,W) only** — so it never mixes information across the z-axis. Passing
`--vision_3d_sta true` injects a lightweight **temporal self-attention** into each Qwen vision block,
between the existing spatial attention and the MLP (own pre-norm `norm3` + residual):

```
h = h + spatial_attn(norm1(h))   # unchanged, per-frame
h = h + temporal_attn(norm3(h))  # NEW: across the gt temporal groups, per spatial location
h = h + mlp(norm2(h))            # unchanged
```

- **Temporal heads** = `round(spatial_heads × 0.25)` (override with `--vision_3d_sta_num_temporal_heads`),
same `head_dim` as spatial → fewer params.
- **Separate 1D RoPE** over the temporal (`gt`) axis — the principled z-position signal (distinct from
the 2D spatial RoPE).
- **Zero-initialised output projection** → at step 0 the temporal path contributes exactly 0 and the
tower reproduces the original bit-for-bit (verified `max|Δ| = 0`). It is **not frozen** — it trains up
from zero, preserving pretrained spatial modelling initially.
- **Per-volume reshape via `grid_thw`** → correct for a single volume, a batched (concatenated) set, and
**variable-resolution** volumes (different `gt`). The tower's `grid_thw` is stashed by a forward
pre-hook and read inside the STA block.
- **Fully opt-in / backwards-compatible.** Off by default; nothing in `sta.py` runs unless enabled. The
encoder output shape is unchanged, so token counts, splicing, batching, and variable-res are unaffected.
- Atlas is unsupported (it is natively 3D); attach raises if `--vision_3d_sta` is set with a non-Qwen tower.

Cost: adds attention to the already-dominant encoder (cheaper per-head with 4× fewer heads, but real);
pair with the throughput levers (coarser patch, ZeRO-2, etc.). STA params round-trip via `vision_3d_config`
(`sta_enabled`, `sta_num_temporal_heads`) so a reloaded checkpoint rebuilds the identical architecture.

## Batched volume encoding & frozen-2D behavior

- **Batched encoding (Qwen towers).** The Qwen adapter encodes all volumes of a micro-batch in **one**
tower forward by concatenating their patches with a multi-row `grid_thw` (`cu_seqlens` isolates each
volume). Verified **bit-identical** to the per-volume loop in fp32 (bf16 differs only by benign
flash-attention accumulation order). **Windowed towers (Qwen2.5-VL)** reorder tokens across the packed
sequence, so they are **not** batch-equivalent and fall back to the per-volume loop automatically
(detected via `window_size`/`fullatt_block_indexes`). Atlas has its own batched adapter.
- **Frozen 2D tower skips the dummy forward.** swift's training path runs a zeroed dummy image through
`model.visual` on no-image batches purely to keep the 2D tower in the DDP graph. That is now **skipped
when the 2D tower is frozen** (`--freeze_vit true` + no images), avoiding a wasted per-step forward
(and, under ZeRO-3, a wasted all-gather of the frozen tower). The dummy is still emitted when the 2D
tower is *trainable* and a batch has no images (needed for gradient-sync).

## Inference / generation

CT volumes are routed through `model.visual_3d` during **generation** as well as training, but **only on
the `transformers` (PyTorch) inference backend** — `swift infer`/`swift eval`/`swift deploy` with
`--infer_backend pt`. The template's `_post_encode` splices the 3D volume features into the `<video>`
positions once at prefill; the 2D image path is left entirely to native HF (images / X-rays are
encoded and merged exactly as upstream). A request with no CT volume is byte-for-byte the upstream path.

**Box-head refine (two-pass decode).** For a checkpoint with a box head, generate as usual, then call
`swift.model.vision_3d.box_head.refine_response_boxes(model, template, messages, videos, response)`. It re-reads
the answer teacher-forced on the same prompt and volume and replaces the digits of every 6-number
`"bbox_3d": [...]` array, in order, with the head's prediction. It returns `(refined_response, boxes)`; with no
head it returns the response unchanged. The text still decides which findings to box and how many boxes there
are. Example usage: `infer_eval/gen_samples_2nov.py` (box IoU before and after refine) and
`infer_eval/gen_viewer_bbox.py` (data for the `viewer_app2.py` box viewer).

**Two-pass zoom (PS3 checkpoints).** Generate once, then set `model.visual_3d._ps3_forced_centers` to the
pass-1 box centres and generate the same prompt again, so the crops sit on the boxes pass 1 wrote. Always reset
it to `None` afterwards. Full procedure and rationale:
[§5 of the 06-Nov changes](#5-two-pass-zoom-at-inference-backbone_ps3_forced_centers-ps3forced_token_centers);
reference implementation: `infer_eval/eval_grounding_freegen.py --two_pass`.

**Spatial crop positions at generation.** For a checkpoint trained with `--vision_3d_ps3_inline_rope spatial`
(saved in its config), the template also rewrites the crop positions at prefill. No flag is needed.

**vLLM (partial).** `vllm_qwen3_5.py` adds `Qwen3_5With3DForConditionalGeneration`, a drop-in vLLM model
class. It builds `visual_3d` (Conv3d patch embed + STA) from the checkpoint's `vision_3d_config`, loads
the trained weights, and adds a `volume` modality that mirrors vLLM's video path. It is registered
in-process by `VllmEngine._maybe_register_vision_3d()` and via the `swift_vision_3d` entry point under
`vllm.general_plugins`, and it only activates when `vision_3d_config` is present. It does **not**
implement the slow-fast cross-attention, so slow-fast checkpoints still need the `pt` backend for CT
inference. See `swift/RL.md` §2.1. **SGLang / LMDeploy** don't support CT volumes. 2D-only requests
work on any backend.

## Checkpoints: saving & reloading a trained 2D+3D model

A full fine-tune (`--tuner_type full`) saves the **whole** model — including `visual_3d.encoder.`* and
`visual_3d.proj.*` — into the checkpoint's safetensors, and records a `vision_3d_config` block in
`config.json` describing how the 3D encoder was built (backbone id, `in_channels`, `encoder_dim`,
`max_tokens`, adapter type, `resampler`, `ct_volume_size`, windows, `variable_tokens`, `sta_enabled` /
`sta_num_temporal_heads`, …) — so a reload rebuilds the identical architecture (resampler, variable mode,
STA temporal blocks) before overlaying the trained weights.

On reload (`--model /path/to/checkpoint`), swift rebuilds the 3D skeleton from that saved config and then
**overlays the trained `visual_3d.`* weights** from the checkpoint (the base VLM load drops them as
unknown keys, so they are loaded explicitly). The attach step fires automatically when `config.json` has
a `vision_3d_config`, and unset `--vision_3d_`* / `--ct_*` flags are backfilled from it — so a reload
script can be as small as `--model <ckpt> --template qwen2_5_vl_ct`. Re-passing the flags still works and
always wins. Note: the base 3D backbone (e.g. Pillar0) is still fetched to rebuild the module skeleton
before the trained weights overlay it, so keep `--vision_3d_trust_remote_code true` reachable on reload.

**Backwards compatibility of the grounding options.** Every option above defaults to the original behaviour,
and `vision_3d_config` records only what a run actually used: `crossattn_gate_mode`, `box_head` (`{dim,
heads}` or null), and inside `ps3` the keys `gt_frac` and `inline` (only when set). Later options follow the same rule:
`embed_norm` (`{rms}`) at the top level, and `crop_proj`, `inline_pos`, `inline_rope` and `jitter` inside `ps3`. For
example, the 06_Nov checkpoints save `embed_norm: {rms: 0.0145}` and `ps3: {..., crop_proj: true, inline_pos:
scaled, inline_rope: spatial, gt_frac: 0.25, jitter: 0.5}`. The grounding attention loss and the coordinate
losses are training-only and have nothing to save. A checkpoint without these
keys reloads exactly as before: tanh gate, no box head, PS3 as saved, no inline crops. It was checked on
real checkpoints: the 6_oct and 30_oct checkpoints load with bit-identical cross-attention weights and
reproduce their teacher-forced losses exactly (`examples/train/liger/compat_check_fix1_boxhead.py`). A checkpoint
trained with `zero_out`, the box head or inline crops reloads with them and with no flags. An explicit flag
always wins, e.g. `--vision_3d_ps3_inline false` turns inline crops off for a checkpoint trained with them.

> **LoRA caveat:** under `--tuner_type lora` the 3D encoder is frozen and PEFT saves only adapters, so
> `visual_3d.`* is not written to the adapter checkpoint. Use `full` (or explicitly make `visual_3d`
> trainable and merge) if you need the trained 3D encoder in the saved checkpoint.

> **torch 2.9 Conv3d:** for torch `2.9.x` ms-swift globally replaces `Conv3d.forward` with an unfold+linear
> fast path (`swift/model/utils.py:_patch_conv3d`) that only models patchify convs (stride==kernel,
> padding==0). The Atlas encoder uses overlapping/padded convs, so that path now **falls back to the
> native Conv3d forward** for any non-patchify geometry instead of raising — required for Atlas to run
> at all (training and inference) on torch 2.9.

---

## Important existing ms-swift arguments (selected)


| Argument                                                          | Notes                                                                                                                                                                                                      |
| ----------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--model`                                                         | Host VLM = LLM + its 2D vision tower. E.g. `Qwen/Qwen2.5-VL-3B-Instruct`.                                                                                                                                  |
| `--tuner_type`                                                    | `full` (train all params; the 3D encoder + projector are trainable) or `lora` (only LoRA adapters on the LLM are trained; the 3D encoder is frozen).                                                       |
| `--freeze_vit` / `--freeze_aligner` / `--freeze_llm`              | Freeze the host's 2D vision tower / aligner(merger) / LLM. `--freeze_vit` defaults **True**; set `false` to also train the 2D encoder. Does **not** affect `visual_3d`.                                    |
| `--learning_rate`, `--vit_lr`, `--aligner_lr`                     | Base LR, and separate LRs for the 2D vision tower / aligner.                                                                                                                                               |
| `--torch_dtype`                                                   | `bfloat16` recommended on H100/L40. (The Atlas 3D encoder always runs in float32 internally for numerical safety; only its projected output is cast to the LLM dtype.)                                     |
| `--attn_impl`                                                     | `flash_attention_2` or `sdpa`. **Note:** with transformers 5.12 + flash-attn we hit `flash_attention_forward() got multiple values for 'cu_seq_lens_q'` in the attention path; `sdpa` is a clean fallback. |
| `--use_liger_kernel`                                              | Enable Liger kernels (fused RMSNorm/SwiGLU/cross-entropy) to cut memory/time; compatible with the CT templates.                                                                                            |
| `--deepspeed`                                                     | `zero2` / `zero3` for sharded multi-GPU training.                                                                                                                                                          |
| `--max_length`                                                    | Max total sequence length (text + all vision tokens). CT volume tokens (`--vision_3d_max_tokens` each) count toward this.                                                                                  |
| `--per_device_train_batch_size`, `--gradient_accumulation_steps`  | Global batch = micro-batch × data-parallel size × grad-accum.                                                                                                                                              |
| `--dataset`, `--split_dataset_ratio`, `--dataset_shuffle`         | Dataset path(s), train/val split, shuffle.                                                                                                                                                                 |
| `--ddp_find_unused_parameters`                                    | Set `true` if some batches lack a modality so an encoder goes unused under DDP (e.g. CT-only data with `--freeze_vit false`). The 3D encoder always runs a (dummy) forward, so it's DDP-safe by itself.    |
| `--eval_steps`, `--save_steps`, `--logging_steps`, `--output_dir` | Standard trainer controls.                                                                                                                                                                                 |


---

## Dataset format

Standard swift chat format; CT volumes go in `videos` and images in `images`:

```json
{"messages": [{"role": "user", "content": "<video>Describe this chest CT."},
              {"role": "assistant", "content": "..."}],
 "videos": ["/path/to/volume.nii.gz"]}
```

`<image>` + `images` for 2D, `<video>` + a volume path for 3D, or both in one sample.

**Multi-array volumes (`.npz` / `.safetensors`).** The loader auto-selects the CT array by key preference
(`ct_data`, `volume`, `image`, `data`, `arr`, `pixel_values`) and never falls back to a `mask`/`seg`/
`label`/`annotation` array. So PE-style files that store the CT under `ct_data` alongside a `mask_data`
load correctly with no renaming; datalake volumes under `image` are unaffected.

## Example / quick test

- Grounding configs (Qwen3.5-2B slow-fast, `examples/train/liger/`):
  - `2_nov_qwen3_5_2b_ct_grounding_fix1.sh`: Fix 1 + box head, 8×H100.
  - `04_Nov_qwen3_5_2b_ct_grounding_bbox_reordered.sh` (8×H100) and `_4gpu.sh`: + reordered SegMed boxes,
  Hungarian matching, `ps3_gt_frac 0.25`, PE dropped.
  - `04_Nov_qwen3_5_2b_ct_grounding_bbox_reordered_ps3_inline_4gpu.sh` / `_8gpu.sh`: + PS3 crops in the LLM sequence.
- Grounding smoke tests (4×L40S, 16 steps, then a flag-less reload, generation and box refine):
`smoke_2nov_fix1.sbatch`, `smoke_04_Nov_bbox_reordered.sbatch`, `smoke_04_Nov_ps3_inline.sbatch`.
- Backwards-compatibility check on real checkpoints: `compat_check_fix1_boxhead.sbatch`.
- CPU unit tests: `python tests/vision_3d/test_<name>.py` for each file in `tests/vision_3d/`
(no pytest needed).

- Training example: `[examples/train/liger/qwen2_5_vl_3b_atlas_3d_ct_liger.sh](examples/train/liger/qwen2_5_vl_3b_atlas_3d_ct_liger.sh)`.
- Smoke test + dummy data: `[test_cases/test_dual_encoder_2d3d.sh](test_cases/test_dual_encoder_2d3d.sh)`,
`[test_cases/make_dummy_mixed_data.py](test_cases/make_dummy_mixed_data.py)`.
- Model-loading / template / dataset unit tests: `[test_cases/](test_cases/)`.

