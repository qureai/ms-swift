"""Pre-flight integrity check of a warm-start checkpoint, run ON THE TRAINING NODE before `swift sft` (11-Nov).

Why: qure8 (login/dev host) returns bit-flipped data when reading nas71 (PCIe AER errors; the same file gave a
different md5 on every read, and the 06_nov segmed count-shuffled JSON had flipped keys like "message3"/"f2om").
A snapshot copied or checked from qure8 cannot be trusted, so verify where the job runs:
  1. if a reference checkpoint dir is given and still exists: md5 of every model-*.safetensors must match it;
  2. every floating tensor must be finite with |w| <= MAX_ABS (an exponent-bit flip turns ~1e-2 into ~1e36).
Exit 1 on any failure (the sbatch then stops before training).

Usage: python preflight_warm_check.py WARM_DIR [REFERENCE_DIR]
"""
import glob
import hashlib
import os
import sys

import torch
from safetensors import safe_open

MAX_ABS = 1e3


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def main(warm, ref=None):
    files = sorted(glob.glob(os.path.join(warm, 'model*.safetensors')))
    assert files, f'no safetensors in {warm}'
    ok = True
    if ref and os.path.isdir(ref):
        for f in files:
            r = os.path.join(ref, os.path.basename(f))
            a, b = md5(f), md5(r) if os.path.exists(r) else None
            same = a == b
            ok &= same
            print(f'[preflight] md5 {os.path.basename(f)} warm={a} ref={b} {"OK" if same else "MISMATCH"}', flush=True)
    else:
        print(f'[preflight] reference {ref!r} not available -> skipping md5 comparison', flush=True)
    n = 0
    for f in files:
        with safe_open(f, 'pt') as g:
            for k in g.keys():
                t = g.get_tensor(k)
                if not t.is_floating_point():
                    continue
                n += 1
                a = t.float().abs()
                nonfinite = int((~torch.isfinite(a)).sum())
                big = int((a > MAX_ABS).sum())
                if nonfinite or big:
                    ok = False
                    print(f'[preflight] BAD {k}: non-finite={nonfinite} |w|>{MAX_ABS:g}: {big} '
                          f'max={float(torch.nan_to_num(a, 0, 0, 0).max()):.3g}', flush=True)
    print(f'[preflight] scanned {n} float tensors -> {"PASS" if ok else "FAIL"}', flush=True)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
