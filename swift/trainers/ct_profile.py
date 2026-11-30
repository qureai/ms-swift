# Copyright (c) ModelScope Contributors. All rights reserved.
"""Opt-in per-micro-batch time breakdown for 3D CT VLM training (19-Nov smoke). OFF unless CT_PROFILE=1.

Per micro-batch (rank 0 prints; every rank measures with cuda syncs, so profiling itself costs a little speed):
  gap      wall time since the previous micro-batch ended = dataloader wait (+ the optimizer step / logging at a
           grad-accumulation boundary, reported separately as gap@opt)
  vis_fwd  model.visual_3d forward (the 3D encoder on the low-res volume + PS3 crops + projections)
  enc_lo / enc_crop   the ViT (visual_3d.encoder) forward calls: 1st call = low-res volume(s), later = PS3 crops
  llm_fwd  rest of the forward (LLM incl. slow cross-attn, loss heads) = forward - vis_fwd
  bwd_llm  backward until the LAST gradient reaches the encoder outputs (LLM + cross-attn + heads backward)
  bwd_enc  rest of the backward (encoder backward incl. gradient-checkpoint recompute)
  patches  ViT input patches per call (low-res, crops); seq = LLM sequence length
CT_PROFILE_SUMMARY_EVERY (default 16 micro-batches) prints means. CT_TORCH_PROFILE_STEP=N additionally runs
torch.profiler on rank 0 for the micro-batches of optimizer step N and prints the top CUDA ops (+ chrome trace in
CT_PROFILE_DIR, default the output dir).
"""
import os
import time
from collections import defaultdict

import torch


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class CTStepProfiler:

    def __init__(self, trainer):
        self.trainer = trainer
        self.rank0 = int(os.environ.get('RANK', '0')) == 0
        self.every = int(os.environ.get('CT_PROFILE_SUMMARY_EVERY', '16'))
        self.torch_step = int(os.environ.get('CT_TORCH_PROFILE_STEP', '-1'))
        self.out_dir = os.environ.get('CT_PROFILE_DIR') or trainer.args.output_dir
        self.installed = False
        self.t_end = None
        self.last_global_step = None
        self.n = 0
        self.acc = defaultdict(list)
        self.tprof = None

    # ---------------------------------------------------------------- hooks
    def install(self, model):
        bb = getattr(model, 'visual_3d', None)
        if bb is None:
            for m in model.modules():
                if hasattr(m, 'visual_3d'):
                    bb = m.visual_3d
                    break
        self.installed = True
        if bb is None:
            return
        self._rf = {}

        def bb_pre(mod, args, kwargs=None):
            _sync()
            self.cur['t_vis0'] = time.perf_counter()

        def bb_post(mod, args, kwargs, out):
            _sync()
            self.cur['vis_fwd'] += time.perf_counter() - self.cur.pop('t_vis0', time.perf_counter())

        def enc_pre(mod, args, kwargs=None):
            _sync()
            self.cur['t_enc0'] = time.perf_counter()
            x = args[0] if args else (kwargs or {}).get('hidden_states')
            self.cur['enc_patches'].append(int(x.shape[0]) if torch.is_tensor(x) else -1)

        def enc_post(mod, args, kwargs, out):
            _sync()
            dt = time.perf_counter() - self.cur.pop('t_enc0', time.perf_counter())
            self.cur['enc_calls'].append(dt)
            for t in (getattr(out, 'pooler_output', None), getattr(out, 'last_hidden_state', None)):
                if torch.is_tensor(t) and t.requires_grad:
                    t.register_hook(self._grad_arrived)

        bb.register_forward_pre_hook(bb_pre, with_kwargs=True)
        bb.register_forward_hook(bb_post, with_kwargs=True)
        enc = getattr(bb, 'encoder', None)
        if enc is not None:
            enc.register_forward_pre_hook(enc_pre, with_kwargs=True)
            enc.register_forward_hook(enc_post, with_kwargs=True)

    def _grad_arrived(self, g):
        _sync()
        self.cur['t_grad_last'] = time.perf_counter()
        return g

    # ---------------------------------------------------------------- per micro-batch
    def run(self, fn, model, inputs):
        if not self.installed:
            self.install(self.trainer.model)
        gs = int(self.trainer.state.global_step)
        boundary = self.last_global_step is not None and gs != self.last_global_step
        self.last_global_step = gs
        _sync()
        t0 = time.perf_counter()
        gap = (t0 - self.t_end) if self.t_end is not None else float('nan')
        self.cur = defaultdict(float)
        self.cur['enc_patches'], self.cur['enc_calls'] = [], []
        if self.rank0 and gs == self.torch_step and self.tprof is None:
            from torch.profiler import ProfilerActivity, profile
            self.tprof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False)
            self.tprof.__enter__()
        orig = self.trainer.compute_loss

        def timed_compute_loss(*a, **k):
            r = orig(*a, **k)
            _sync()
            self.cur['t_fwd_end'] = time.perf_counter()
            return r

        self.trainer.compute_loss = timed_compute_loss
        try:
            out = fn()
        finally:
            self.trainer.compute_loss = orig
        _sync()
        t1 = time.perf_counter()
        self.t_end = t1
        fwd = self.cur['t_fwd_end'] - t0
        tg = self.cur.get('t_grad_last') or self.cur['t_fwd_end']
        enc = self.cur['enc_calls']
        rec = {'gap@opt' if boundary else 'gap': gap, 'fwd': fwd, 'vis_fwd': self.cur['vis_fwd'],
               'enc_lo': enc[0] if enc else 0.0, 'enc_crop': sum(enc[1:]), 'llm_fwd': fwd - self.cur['vis_fwd'],
               'bwd_llm': tg - self.cur['t_fwd_end'], 'bwd_enc': t1 - tg, 'total': t1 - t0}
        ids = inputs.get('input_ids')
        seq = int(ids.shape[-1]) if torch.is_tensor(ids) else -1
        for k, v in rec.items():
            if v == v:                                             # not NaN
                self.acc[k].append(v)
        self.n += 1
        if self.rank0:
            print(f'[CT_PROFILE] step {gs} mb {self.n}: ' + ' '.join(f'{k}={v:.2f}' for k, v in rec.items())
                  + f' | seq={seq} patches={self.cur["enc_patches"]} '
                  f'mem={torch.cuda.max_memory_allocated() / 2**30:.1f}G', flush=True)
            if self.n % self.every == 0:
                tot = sum(self.acc['total']) or 1.0
                parts = ' '.join(f'{k}={sum(v) / len(v):.2f}s({100 * sum(v) / tot:.0f}%)' for k, v in self.acc.items()
                                 if k != 'total')
                print(f'[CT_PROFILE] SUMMARY last {len(self.acc["total"])} micro-batches: mean total='
                      f'{tot / len(self.acc["total"]):.2f}s/mb | {parts}', flush=True)
                self.acc = defaultdict(list)
        if self.tprof is not None and gs > self.torch_step:
            self._finish_torch_profile()
        return out

    def _finish_torch_profile(self):
        p, self.tprof = self.tprof, False
        p.__exit__(None, None, None)
        print('[CT_PROFILE] torch.profiler top CUDA ops (one optimizer step):\n'
              + p.key_averages().table(sort_by='cuda_time_total', row_limit=35), flush=True)
        try:
            os.makedirs(self.out_dir, exist_ok=True)
            path = os.path.join(self.out_dir, f'ct_torch_profile_step{self.torch_step}.json')
            p.export_chrome_trace(path)
            print(f'[CT_PROFILE] chrome trace -> {path}', flush=True)
        except Exception as e:  # noqa
            print(f'[CT_PROFILE] trace export failed: {e}', flush=True)
