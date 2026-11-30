# 3D Grounding — required changes per proposal

Status (29 Oct 2026): **B1, B2, D1, D2 and D3 (phases 1 and 2) are implemented**. They are all off by
default, covered by CPU tests and an L40S smoke test. **B3, C1 and C2 are dropped** by request. §0 is implemented only as far as D3 needs: parsed finding boxes reach the backbone as tensors,
but `coord_token_mask` is not built. The sections below are the original scoping; deviations are listed
next.

## Implementation status

| Item | Flag (all default off) | Code | Status |
|---|---|---|---|
| B1 | `--vision_3d_fast_rope_3d` | `vision_3d/volume_rope.py`, `volume_mixin._prepare_volumes`/`_get_get_rope_index`, `attach.py` | done |
| B2 | `--vision_3d_crossattn_pos` (+ `_n_freq`, default 8) | `slowfast.LLMCrossAttnBlock` (`k_pos`/`v_pos`), `backbone.grid_token_coords`/`crop_token_coords`, `volume_mixin._stash_slow_tokens` | done |
| D1 | `--ct_inplane_tokens N` | `utils/ct_volume_io.smart_resize_dims`, template args | done |
| D2 | `--vision_3d_fast_grid_override Tf,Hf,Wf` | `attach.resolve_fast_grid`, `base_args._recover_vision_3d_args` | done |
| §0 (subset) | (with PS3) | `utils/ct_boxes.py`, `volume_mixin._load_ct_inputs`, collator | boxes → tensors only |
| D3 phase 1 | `--vision_3d_ps3`, `_k`, `_crop`, `_zoom`, `_exclude_channels`, `--vision_3d_ps3_sel_lambda` | `vision_3d/ps3.py`, `backbone._ps3_forward`, `qwen_vl.py` (`encoder_kwargs`), trainer | done |
| D3 phase 2 | `--vision_3d_ps3_inject_layers 5,11,17,23` | `ps3.PS3Injector` | done |
| D3 phase 3 | — | — | not started (question-conditioned selection) |
| Fix 1 | `--vision_3d_crossattn_gate_mode zero_out`, `--vision_3d_crossattn_reinit auto` | `slowfast.LLMCrossAttnBlock` (`gate_mode`, `kv_norm`/`o_norm`, `reinit_`), `attach._maybe_reinit_cross_blocks`, LR group | done (see below) |
| Box head | `--vision_3d_box_head` (+ `_dim`, `_heads`; trainer `_lambda`, `_attn_lambda`, `_exclude_channels`) | `vision_3d/box_head.py`, `backbone.box_head_loss`/`box_head_predict`, `volume_mixin._stash_box_queries`, trainer | done (see below) |
| 05-Nov crop fixes | `--vision_3d_embed_norm`, `--vision_3d_ps3_crop_proj`, `--vision_3d_ps3_inline_pos scaled`, `--coord_dist_loss_lambda`, `--coord_box_loss_lambda` | `slowfast.EmbedRMSNorm`/`CropProjector`, `backbone._ps3_inline_embeds`, `utils/coord_loss.py`, trainer | done — explained in `README_VISION_3D.md` → "Grounding in the LLM itself" |
| 06-Nov grounding attention loss | `--vision_3d_ground_attn_*` | `vision_3d/ground_attn.py`, `volume_mixin._stash_ground_attn`, trainer `_add_ground_attn_loss` | done (same README section §1) |
| 06-Nov spatial crop RoPE | `--vision_3d_ps3_inline_rope spatial` | `ground_attn.spatial_crop_positions`, `volume_mixin._spatial_crop_position_ids` | done (§2) |
| 06-Nov training crop mix / jitter | `--vision_3d_ps3_gt_frac 0.25`, `--vision_3d_ps3_jitter 0.5` | `backbone._ps3_forward` | done (§3–4) |
| 06-Nov two-pass zoom | `backbone._ps3_forced_centers` (inference, set by the caller) | `ps3.forced_token_centers`, `backbone._ps3_forward`, `infer_eval/eval_grounding_freegen.py --two_pass` | done (§5) |
| 06-Nov order-free box head | `--vision_3d_box_head_match hungarian_any` | `backbone.box_head_loss` | done (§6) |

### Fix 1 + box head (2-Nov)

Diagnosis (30_oct ckpt-5800, `infer_eval/grounding_deep_diag.py`): the legacy tanh cross-attn gate never opened in
ANY slow-fast run (|tanh(gate)| <= 8e-4), so the slow tokens, PS3 crops and B2 tags had zero effect; the fast
16x8x8 grid alone caps nodule IoU at ~0.01.

* `zero_out`: `out = h + (1 + gate) * o_proj(o_norm(attn(LN(kv))))`, `o_proj` zero-init -> identity at init, no
  multiplicative gate on the gradients. `kv_norm` + parameter-free `o_norm` and training at `--vit_lr` (not the
  aligner LR) are REQUIRED: without them one Adam step took the LM loss 0.6 -> 11 (smoke 93602). With them the
  smoke eval loss is 0.44-0.49 (baseline 0.52). `auto` re-init discards the tanh-era (noise-drifted) blocks when
  warm-starting; a zero_out checkpoint is never re-initialised. tanh mode / old checkpoints: bit-identical.
* Box head: the LLM's final hidden state at each `"bbox_3d": [` points (attention over slow + PS3 tokens with
  Fourier positions) to the box; loss 5*L1 + 2*(1-GIoU) + attn_lambda * -log(attention mass on the GT box).
  Inference: `box_head.refine_response_boxes` (two-pass: generate, then replace each box with the head's).
  Head loss starts ~13 vs LM ~1 -> use `--vision_3d_box_head_lambda 0.2`.
* Config: `examples/train/liger/2_nov_qwen3_5_2b_ct_grounding_fix1.sh`; smoke `smoke_2nov_fix1.sbatch`;
  real-checkpoint compat check `compat_check_fix1_boxhead.py`; tests `tests/vision_3d/test_fix1_box_head.py`.

The config with every toggle in one block is
`examples/train/liger/30_oct_qwen3_5_2b_ct_grounding_fullft.sh`; it is not launched and its `WARM` is a
placeholder. The tests are in `tests/vision_3d/test_grounding_3d.py` (run with
`python tests/vision_3d/test_grounding_3d.py`).

**Deviations from the design below**

- **B2 was added after the first PS3 pass.** Every slow token, PS3 crop tokens included, carries its
  normalised (z, y, x) in the GLOBAL volume frame. These go into two separate zero-initialised Linears,
  `k_pos` and `v_pos`, fed raw coordinates plus 8 Fourier bands per axis, so `k_proj`/`v_proj` shapes are
  unchanged. Old checkpoints load with the new weights starting at exactly 0. `v_pos` includes the raw
  coordinates, so the attention output contains the attended tokens' centroid (unit-tested).
- **The injection context is pooled.** Low-res hidden states are captured at the injection layers
  detached and mean-pooled per 2×2 merge block. Each crop slab attends to the one low-res slab nearest
  its z-centre. That is about 4× less memory than storing them raw.
- **Context positions are fractional.** The context keys are rotated at their low-res positions scaled
  into the crop's high-res units, using real-valued positions. Crop queries use integer global
  positions.
- **STA fix.** `sta.py` now passes `grid_thw` to the STA blocks as a forward argument. Without it,
  gradient checkpointing recomputes the low-res pass with the crop grid once PS3 calls the tower twice
  per step. Outputs are unchanged for a single call.
- **Restrictions.** PS3 rejects `--ct_augment`, `ct_window_base minmax`, non-slow-fast models and
  non-Qwen-VL encoders. Inference is supported on the transformers backend only.

**The problem.** Anatomy grounding works (ckpt-9600: mIoU 0.56, R@0.3 0.79). Nodule, disease, PE and
CAC grounding are about zero (R@0.1 = 0). Predicted boxes repeat a fixed xy template that does not
depend on the image (see `infer_eval/` results and the samples from 27_oct ckpt-2700).

---

## 0. Shared infrastructure: put GT boxes into the batch (needed by B3, C1, C2, D3)

Today, boxes exist only as text inside the assistant response (`"bbox_3d": [z0, z1, x0, y0, x1, y1]`,
normalised 0–1000). Four proposals need them as tensors at training time.

- **Template** (`Qwen2_5_VL_CT_Template._encode`, `swift/template/templates/qwen.py`). Parse every
  `bbox_3d` list (plus label/vessel) from the GT response. Record for each box:
  - its 6 coordinates;
  - the **label-token indices** of its digit tokens.

  Digits are single tokens (ids 15–24), so this is an exact character-span → token mapping.
  Output: `gt_boxes` (n_box × 6), `gt_box_sample_idx`, and `coord_token_mask` (same shape as `labels`,
  with a per-token box id).
- **Collator.** Pad and concatenate these like `volume_uids` / `video_grid_thw`. Add them to the
  forward-kwargs whitelist (`pre_forward_hook` drops unknown kwargs; see the slow-fast gotchas memory).
- **Axis convention.** Boxes are `[z0,z1,x0,y0,x1,y1]`. Mapping to the token grid needs x→W and y→H.
  Reuse and verify the mapping in `infer_eval/viewer_app2.py`, which draws boxes correctly. Add a unit
  test: rasterise an anatomy box onto the token grid and check that it lands on the organ.
- **Box → token mask.** Given a volume's merged grid `(gt, gh, gw)`, convert a box to the set of slow
  tokens it overlaps. Boxes smaller than one token (most nodules, CAC) get the containing token,
  dilated by 1.
- Effort: about **2–3 days** including tests. It is pure data plumbing with no effect on the model,
  so it's low risk.

---

## A2. Resolution arithmetic (done; numbers from the actual `smart_resize_dims`)

Budget is 12k merged tokens. A merged token is 2 resized slices × 32×32 resized px (patch 16, merge 2).
The current resize **shrinks all three axes by the same factor**:

| Native volume | Resized | Slow grid (gt,gh,gw) | Slow token, in-plane | Slow token, z | Fast token (16,8,8) |
|---|---|---|---|---|---|
| 120×512×512 | 110×448×448 | 55×14×14 | 37 px | 2.2 slices | 64 px × 7.5 slices |
| 300×512×512 | 202×320×320 | 101×10×10 | **51 px** | 3.0 slices | 64 px × 19 slices |
| 600×512×512 | 322×256×256 | 161×8×8 | **64 px** | 3.7 slices | 64 px × 38 slices |

- A 4 mm nodule at 0.7 mm/px is about 6 px, roughly **1/8 to 1/10 of one slow token** across. CAC is
  smaller still.
- **Thin-slice scans are hit hardest.** At 600 slices the slow path has only 8×8 tokens per slab, no
  finer than the fast grid. The budget is being spent on z, where adjacent slices are nearly identical.
- The ViT's pre-merge patches are 16 resized px, so the pre-merge features are 2× finer in-plane than
  what currently enters the slow path. This is relevant to D3.
- Next step to make this concrete: histogram the native `D` across the training volumes by reading the
  safetensors headers only. That tells us how many scans fall in the 51–64 px regime.

**Conclusion.** Anatomy spans hundreds of tokens; findings cover a fraction of one. The
anatomy-versus-findings gap is what you'd expect from object size versus token size, and fixing it
means changing the resolution, which is Group D.

---

## B1. Give fast tokens real 3D M-RoPE positions

**Current.** The template sets `video_grid_thw = [1, 2, 2N]` (`volume_mixin._prepare_volumes`). In
Qwen3.5's `get_vision_position_ids`, with spatial merge 2, that becomes an LLM grid of t=1, h=1, w=N.
So all 1024 fast tokens share one t and one h position, and w runs 0…1023. Text after the volume is
pushed N=1024 positions later. Nothing in the model sees the 16×8×8 structure.

**Pitfall: passing `[16,16,16]` as-is breaks.** Qwen3.5's `get_rope_index` (transformers
`modeling_qwen3_5.py`) first does
`video_grid_thw = repeat_interleave(video_grid_thw, video_grid_thw[:,0]); video_grid_thw[:,0] = 1`.
It splits every video into t separate one-frame grids and expects each frame to be its own `<video>`
token group, separated by timestamp tokens. Our volume is **one** contiguous block of 1024 tokens. It
would get positions for only the first 8×8 frame, and every later grid lookup would be misaligned.
Qwen3.5 has no native "t channel = z" for one contiguous block; it encodes time through the sequence
offset between frames.

**Required change.**
- **Override `get_rope_index` on the CT model instance.** Patch it in `attach.py` when `slowfast` is on,
  so swift's collator (`qwen.py:_get_position_ids` → `base_model.get_rope_index`) and HF generation's
  prefill both use it. In the override, **video groups are volumes and are not split**. Their positions
  are `(start+z, start+y, start+x)` over the fast grid `(Tf, Hf, Wf)`, and `current_pos` advances by
  `max(Tf, Hf, Wf)`. Images and text stay exactly as upstream. The interleaved M-RoPE
  (`mrope_section [11,11,10]`, `partial_rotary_factor 0.25`, i.e. 32 rotary frequency pairs) then gives
  each axis about 11 frequency bands.
- **Template.** Emit `video_grid_thw = [Tf, 2·Hf, 2·Wf]` (`[16,16,16]` for 16×8×8). The token count is
  unchanged (1024).
- **Patch the instance method, not just the collator.** HF's Qwen3.5 forward recomputes positions and
  `rope_deltas` at generation prefill. If only the collator is changed, decode-time positions would
  disagree with training.
- **Ordering check.** The 3D pooled fast tokens are gt-major (z outer, then h, then w) in
  `fast_pool_3d`. That matches `get_vision_position_ids`'s repeat pattern, but needs a unit test.

**Compatibility.** No new parameters. It can warm-start from any checkpoint, but the LLM has spent more
than 18k steps on the 1D ramp, so expect a short re-adaptation. Fine for a new run; don't switch it
mid-run on a resume. vLLM is unaffected, since it doesn't support slow-fast anyway.

**Effort:** about **1–2 days** plus a unit test that position ids form a 3D lattice. **Risk:** low.
**Value per hour:** highest.

---

## B2. Position on the cross-attention keys and values

**Current.** `LLMCrossAttnBlock` (`slowfast.py`) uses `k_proj(slow_kv)` and `v_proj(slow_kv)` with no
coordinates. The slow tokens carry position only implicitly:
- **in-plane:** from the ViT's learned absolute `pos_embed`, added at the input and interpolated
  bilinearly;
- **z:** only from STA's **relative** 1D RoPE, so there is **no absolute z signal** at all.

The cross-attention output is a weighted sum of values that contain no coordinates.

**Required change** (all additive and zero-initialised, so it is warm-start safe):
- **Coordinates per slow token.** In `Vision3DBackbone._slowfast_forward`, the per-volume merged grid
  `(gt, gh, gw)` is already computed. Emit normalised `(z, y, x) ∈ [0,1]` for each slow token in the same
  gt-major order. Stash `_slow_coords` next to `_slow_tokens`. `volume_mixin._stash_slow_tokens` pads
  them into `_slow_coords_padded` alongside `_slow_kv_padded` (the existing `slow_max_tokens` truncation
  must be applied to both).
- **Keys.** Apply 3D RoPE to `k` using `(z, y, x)`, splitting the 256-d head into three bands, *or* add
  a learned Fourier-feature projection to `k`. Queries are text tokens with no volume coordinate, so
  rotating only the keys acts as an absolute position code the query content can learn to select.
  An additive `k_pos` Linear is simpler and equivalent here; RoPE is optional.
- **Values (the important part).** Add `v_pos = Linear(F → nkv·hd)` with **zero init**, applied to
  `[raw (z,y,x), Fourier(z,y,x)]`, and use `v + v_pos`. Including the raw coordinates means the
  attention output linearly contains the **attention-weighted centroid** of the attended tokens, so the
  LLM can read coordinates off directly.
  - **Don't widen `v_proj`'s input.** That changes its weight shape, and `_load_trained_vision_3d_weights`
    (`strict=False`) would then fail on a size mismatch. Separate additive modules load cleanly as
    "missing" keys and start at zero.
- **`vision_3d_config`.** Record `crossattn_pos: {k: rope|fourier, v: fourier, n_freq}` so reloads
  rebuild the same layers.

**Effort:** about **3–4 days** including tests (zero-init identity test, coordinate ordering test).
**Risk:** low to medium. **Prerequisite** for B3 and D3.

---

## B3. Supervise cross-attention with the GT boxes

**Current.** Nothing supervises where the cross-attention looks. Cross-attention runs only at LLM layers
**3, 11, 19**. The final full-attention layer, 23, has no cross-attention block.

**Required change.**
- **Get the attention weights.** The block uses SDPA, which doesn't return them. Don't change that.
  Instead, for the *supervised* query rows only, recompute `softmax(q·kᵀ/√d)` explicitly. That's a few
  dozen box-token rows against ≤12k keys, which is cheap.
- **Gradient checkpointing.** Decoder layers are recomputed under `use_reentrant=false`, so a loss
  computed inside the hook would be counted twice. Use the existing hidden-state capture pattern: a
  forward hook stores the block *input* hidden state for the supervised layer. In `compute_loss`, gather
  the box-token rows, re-apply `norm`/`q_proj` and `k_proj` on the stored K/V, and compute the KL loss.
  Gradients flow through the stored tensor, outside the checkpointed region.
- **Target.** For each box's coordinate tokens (from §0's `coord_token_mask`), the target distribution
  is uniform over the slow tokens inside the (dilated) box (§0 box → token mask). Loss is
  `KL(target ‖ mean-over-heads attention)`, weighted by `--vision_3d_attn_sup_lambda`.
- **Which layer.** The proposal asks for the final layer. Options:
  - (a) supervise layer 19, the last existing cross-attention layer; no new parameters;
  - (b) add a zero-gated cross-attention block at layer 23 (`crossattn_layer_idxs` +[23]) and supervise
    that. This is additive and warm-start safe.

  Start with (a) and ablate (b).
- **Scope.** Only rows from bbox channels (`loc_*`, `nod_bbox`, `anat_loc`, `omnict_bbox`,
  `seg_anat_abn`, and tool-report boxes) contribute. Weight finding boxes above anatomy boxes (see C2).

**Effort:** about **4–5 days** after §0 and B2. **Risk:** medium (tiny targets; head-averaging choice).

---

## C1. Geometric auxiliary loss (L1 + GIoU)

**Current.** Coordinates are plain digit tokens with no padding: `552` becomes `5`,`5`,`2`, while `61`
is two tokens and `9` one. Cross-entropy treats being off by one the same as being off by 300.

**Required change.**
- **Logits at coordinate positions only.** Liger never materialises logits. Reuse the presence-CE path:
  the captured final hidden state at `coord_token_mask` positions, times the **10 digit rows** of
  `lm_head`. That's a 10-way softmax, so memory is negligible.
- **Differentiable value.** Under teacher forcing, the expected digit at each position is
  `Σ p(d)·d`. The coordinate value is `Σ 10^k · E[d_k]`, using the GT digit count. Use L1 on each
  coordinate and GIoU on the 6-coordinate box assembled from those expectations. Boxes are matched by
  position, because teacher forcing aligns the i-th predicted box with the i-th GT box, so no Hungarian
  matching is needed. GIoU still gives a gradient for non-overlapping boxes.
- **Caveat: variable digit count.** Whether a number gets 2 or 3 digits is decided by the `,` token,
  not by digit probabilities, and the expectation can't see that choice. Recommended companion data
  change: **zero-pad coordinates to 3 digits** (`000`–`999`, with `1000` mapped to `999`). Then every
  coordinate is exactly 3 tokens with fixed place values. This needs a data rebuild of the bbox/tool
  JSONs and a short re-adaptation; the parser in `merge_iou.py` already handles it.
- **Alternative if (C1) looks heavy.** Distance-aware soft labels: replace one-hot digit targets with a
  Gaussian over neighbouring digits, weighted more heavily on the hundreds digit. Same infrastructure,
  less code.

**Effort:** about **3–4 days** after §0 (+1–2 days for the zero-padding data rebuild). **Risk:** medium
(teacher-forced expectations only partly reflect free-running generation).

---

## C2. Up-weight coordinate tokens

**Current.** The 6× presence weighting is implemented as an extra `(w−1)·CE` term, computed from the
captured hidden state at selected positions (`_presence_weight_extra_loss`). **Swift's built-in
`loss_scale` is not usable here.** Passing `loss_scale` makes `compute_loss` drop Liger's fused CE and
materialise full-vocabulary logits (`seq2seq_trainer.py:531`), which would OOM at 248k vocab × up to
18k tokens.

**Required change.**
- Generalise `_presence_weight_extra_loss` to take a position mask and per-position weights. The mask
  is §0's `coord_token_mask`, or a simpler fallback: digit tokens between `"bbox_3d": [` and `]`,
  found by scanning `labels`.
- Weights by channel or label, e.g. `--coord_ce_w '{"loc_nodule":4,"nod_bbox":4,"loc_abn":4,"loc_cac":4,"anat_loc":1,"omnict_bbox":1}'`,
  and optionally ×2 on the hundreds digit.
- Log `loss/coord_<channel>` through the existing channel-loss path.

**Effort:** about **1–2 days**. **Risk:** low. Cheapest of the objective changes and composes with C1.

---

## D1. Anisotropic resizing (shrink z harder, keep in-plane)

**Current.** `smart_resize_dims` (`swift/utils/ct_volume_io.py`) shrinks all axes by one factor `s`
(see the A2 table).

**Required change.**
- Add `--ct_inplane_min_tokens` (or `--ct_z_budget_frac`). Fix the in-plane grid first, e.g. 16×16
  merged tokens = 512 px, which is native in-plane. Then give the remaining budget to z:
  `gt = max_tokens // (gh·gw)`. With 12k tokens that's 46 slabs at 32 px in-plane, versus today's
  51–64 px.
- z downsampling uses the same trilinear `resize_volume`, which already averages over slices. That is
  better than dropping slices, because a single-slice finding is diluted rather than lost.
- **Labels are unaffected.** Boxes are fractions of the volume, so they don't depend on the resize.
- **Interactions.**
  - STA's ±5-slab window now spans more physical z (5 slabs × 6.5 slices). That's acceptable but worth
    reconsidering.
  - The fast pool adapts automatically.
  - `vision_3d_config.variable_tokens` reloads are fine. Record the new policy in `vision_3d_config` so
    inference resizes the same way.
- **Data-loader memory.** In-plane gets bigger and z smaller, so total voxels stay roughly constant. No
  change to `/dev/shm` pressure.

**Effort:** about **1 day** plus a geometry unit test. **Risk:** low. **Best resolution gain per
hour.** It needs a new run (the encoder sees a different scale), warm-started.

---

## D2. Rebalance the fast grid (ablation)

- **Flag only:** `--vision_3d_fast_grid 8,11,11` (968 tokens, about 46 px in-plane). `proj_fast`'s input
  dimension depends on the pool mode, not the grid, so **checkpoints load unchanged**.
- After B1, the template must emit `video_grid_thw = [8, 22, 22]`; B1's override handles any
  `(Tf,Hf,Wf)`.
- After D1, the slow grid is 16×16 in-plane, so 8×11×11 pools it non-uniformly. 8×16×16 (2048 tokens)
  is the natural companion if the sequence budget allows.

**Effort:** a config change. Run it as an ablation after B1, B2 and D1 are in.

---

## D3. PS3-style selective high resolution — detailed scoping

### Verdict: **feasible**, about 3–4 engineering weeks in phases, plus a new (warm-started) run

Every hook it needs exists in the stack:
- The Qwen3.5 vision forward **accepts precomputed `position_ids`, `bilinear_indices/weights` and
  `cu_seqlens` through kwargs** (`transformers/vision_utils.py`). So crops can be given **global-frame
  positions** without forking the tower.
- `visual_3d` is already trainable and batched by `cu_seqlens`.
- The slow cross-attention path can take extra K/V.
- New modules load through the `strict=False` overlay.

The hard parts are the low-res KV injection (custom vision attention) and keeping memory and
step time in check.

### Proposed design

**1. Selection head** (bottom-up first)
- What: `visual_3d.sel_head`, a 2-layer MLP over the **low-res merged tokens** (2048-d, the slow tokens
  that already exist). It outputs a per-token "zoom here" logit.
- Supervision: §0's box → token masks from **nodule, abnormality and CAC** boxes (anatomy excluded).
  Use a focal/BCE loss, since positives are very sparse: a few tokens out of about 10k.
- Data: `loc_nodule` 262k, `loc_abn` 273k, `loc_cac` 55k, `nod_bbox` 273k, plus tool-report boxes,
  which is plenty. Other datasets mask this loss to zero.
- Later: add top-down conditioning by mixing in a pooled question embedding (FiLM) once bottom-up recall
  is good.

**2. Region proposal**
- Take the top-K score peaks with 3D NMS. Each defines a sub-volume of fixed native size, e.g.
  **16 native slices × 96×96 native px**.
- **Use a fixed K per volume** (pad with random or low-score regions). Every rank then runs the same
  graph, avoiding the DeepSpeed/DDP param-usage hangs we've hit before.
- **Training selection** = GT-centred, jittered crops for samples with boxes + top predicted + random
  negatives. PS3-style teacher forcing; it avoids learning only from the head's early mistakes.
- **Inference selection** = predicted only.

**3. High-res source pixels**
- **Current:** the loader keeps only the resized, windowed 11-channel volume (bf16). For a 300-slice
  scan that's about 202×320×320×11×2 B ≈ **455 MB**.
- **Change:** also return the **native HU volume as int16**, about 157 MB for 512²×300. That's about +35%
  host memory and `/dev/shm` per volume. We've had `/dev/shm` Bus errors before, so re-check the
  `--mem` headroom and the worker/prefetch settings.
- **Crop on GPU:** window to 11 channels and **standardise using the low-res volume's per-channel
  mean/std**, not the crop's own statistics, so crop and global inputs share a scale. Upsample 2× in-plane.
- **Token geometry at 2× zoom:**
  - merged token = 16 native px (≈11 mm);
  - pre-merge patch = **8 native px**;
  - per crop (8 slabs × 6×6 merged) = 288 merged tokens;
  - K=8 → **≈2.3k extra merged tokens (+20%)**.
- At 4× zoom (8 px per merged token) it's ≈9.2k tokens (+75%). Start at 2× and route **pre-merge**
  crop features (8 px) through a small `crop_proj` (1024→2048) if 16 px is still too coarse.

**4. High-res pass through the same encoder, in the global frame**
- **Positions:** call `visual_3d.encoder(crop_patches, grid_thw=crop_grids, position_ids=…,
  bilinear_indices=…, bilinear_weights=…)`.
  - `position_ids` = the crop's (row, col) in **high-res global units**, i.e. global offset × zoom +
    local. These stay integers, so the RoPE table is still valid.
  - `bilinear_*` = the learned 48×48 `pos_embed` sampled at the crop's **fractional global window**,
    computed by our own helper that mirrors `get_vision_bilinear_indices_and_weights`.
  - Each crop is then positioned consistently with where it sits in the full volume.
- **STA:** works per crop (8 slabs; the ±5 window covers nearly all of them). No change.

**5. Low-res KV injection (what makes this better than a context-free zoom)**

There is no zoom-in tool in this repo (only the DeepEyes GRPO example), so the comparison is with
encoding crops context-free.
- **Capture:** during the low-res pass, forward hooks on a **subset of vision blocks** (e.g. 4 of 24:
  5, 11, 17, 23) store the hidden states, **detached** (stop-gradient, as in PS3), but only for:
  - the slabs overlapping each crop's z-range ± margin, at full in-plane;
  - a pooled global summary (the fast 16×8×8 grid).
- **Crop pass:** at those blocks, swap in a custom `Qwen3_5VisionAttention.forward` that builds K/V
  from `[crop tokens ; context tokens]`. Context tokens go through the same `norm1` + `qkv` weights and
  get rotated at their **global positions scaled to the high-res units**. Call
  `flash_attn_varlen_func` with **different `cu_seqlens_q` / `cu_seqlens_k`**. Queries are crop tokens
  only.
- **Why only a subset of slabs and layers:** storing all pre-merge low-res hidden states would cost
  about 40k tokens × 1024 × 2 B × 24 layers ≈ 2 GB per volume (8 GB at bs4). Slab-local context at 4
  layers is about 50–100 MB.
- **Optional gating:** an `inject_gate` initialised at zero, so the crop pass starts as plain
  context-free encoding.

**6. Into the LLM: slow path only**
- The merged (or pre-merge + `crop_proj`) crop tokens are **appended to the slow K/V** of their sample,
  with **B2 coordinate embeddings** for their global (z,y,x).
- That's what lets "the model looked at the zoomed nodule" turn into coordinates. Without B2, crops only
  add detail with no location.
- Raise `--vision_3d_slow_max_tokens` by K × crop tokens.
- Fast tokens and the sequence length are unchanged.

### What changes, file by file
| File | Change |
|---|---|
| `swift/utils/ct_volume_io.py`, `volume_mixin.py` | Also return the native int16 HU volume; collate it as a list; GPU windowing + standardisation helper for crops |
| `swift/template/templates/qwen.py` | §0 GT box parsing → `gt_boxes`, `coord_token_mask` |
| `swift/model/vision_3d/backbone.py` | `sel_head`; region proposal (top-K + NMS, fixed K); crop patchify; second encoder pass; append crop tokens and coordinates to the slow stash |
| new `swift/model/vision_3d/ps3.py` | Crop geometry, global-frame `position_ids` / `bilinear_*` builders, the context-injecting vision attention, the low-res hidden-state capture hooks |
| `slowfast.py` | B2 coordinate embeddings (prerequisite) |
| `seq2seq_trainer.py` | Selection loss (+ selection recall@K logging) on bbox channels |
| `attach.py`, `arguments` | `--vision_3d_ps3`, `_ps3_k`, `_ps3_crop`, `_ps3_zoom`, `_ps3_inject_layers`, `_ps3_sel_lambda`; record in `vision_3d_config` |
| `infer_eval/` | Selection-recall eval: fraction of GT findings inside the selected regions, per label |

### Phasing
1. **Phase 1 (≈1.5 weeks):** §0 + B2 + selection head + GT/predicted crops encoded **without
   injection** (global positions only) → crop tokens added to the slow K/V with coordinates. Track
   **selection recall@K** (fraction of GT findings fully inside a selected region) and grounding IoU on
   the disease, nodule and CAC subsets.
2. **Phase 2 (≈1 week):** low-res KV injection at 4 vision blocks; ablate against Phase 1.
3. **Phase 3:** top-down (question-conditioned) selection; tune K and zoom for recall.

### Risks and mitigations
- **Selection recall is the ceiling.** A missed region becomes a confident false negative. Tune for
  recall with a generous K (8–16), report recall per label (CAC and small nodules first), and keep the
  low-res slow path as a fallback for anything not selected.
- **Step time.** Expect +20–40% encoder work at 2× zoom with K=8, plus the injection overhead. Measure
  with `inference_and_benchmark/benchmarks/ctvlm_benchmark` before launching. Current runs take about
  63 s/step and about 15 days per epoch.
- **Memory.** Detached, slab-local injection; fixed K; existing gradient checkpointing covers the crop
  pass.
- **DDP/ZeRO uniformity.** Fixed K and always running the crop pass (dummy crops on volume-less ranks),
  as is already done for `visual_3d` and the cross-attention.
- **Positional correctness.** Unit tests: a crop at zoom 1 placed exactly over a low-res region must
  reproduce that region's `position_ids` and `pos_embed` exactly.
- **Inference.** The PT backend works (one extra encoder pass at prefill). vLLM is not supported
  (slow-fast already isn't).
- **Checkpoints.** All new modules are additive and start inert (zero gates / zero-init where it
  matters), so it warm-starts from the 6_oct or 27_oct checkpoints. It needs a **new run**; it can't be
  enabled on a `--resume_from_checkpoint`.

---

## Recommended order

1. **B1** (1–2 d) and **D1** (1 d): cheapest, clear mechanism, no new parameters.
2. **§0** box plumbing (2–3 d), then **C2** (1–2 d).
3. **B2** (3–4 d), the prerequisite for B3 and D3.
4. **B3** and/or **C1** (≈1 week together).
5. **D2** ablation.
6. **D3 Phase 1 → 2 → 3** (3–4 weeks).

B1 + D1 + C2 + B2 could all go into **one** warm-started run (about 2 weeks of engineering) and be
evaluated with the existing grounding-IoU and sample tooling. D3 should come after, so that its gain is
measured against a baseline that already has correct positions.
