"""Ext-1 retrieval with one visual representation per image. No postprocessing."""
from pathlib import Path
import json
import time
import numpy as np
import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze
from experiments.text_visual_fusion import evaluate
from tf_sbir import metrics


def run(tag, commit, files, scorer, diagnostics, logs):
    # Each scorer computes similarities before any diagnostic is applied to them.
    start = time.monotonic()
    _, gl, src = io.labels()
    ql = gl[src]
    assert len(ql) == 14179 and len(gl) == 17100 and len(ql.unique()) == 25
    result = []
    for lo in range(0, len(ql), 64):
        sl = slice(lo, min(lo+64, len(ql)))
        v = scorer(sl).cpu()
        assert v.shape == (len(ql[sl]), len(gl)) and v.dtype == torch.float32
        assert torch.isfinite(v).all() and v.abs().max() <= 1.00001
        r = evaluate.batched_metrics(v, ql[sl], gl, 0, 100)
        if lo%2048 == 0:
            check = metrics.evaluate_batch(list(zip(v, ql[sl], strict=True)), gl, 0, 100)
            torch.testing.assert_close(r, check, rtol=0, atol=1e-6)
            print("evaluated", lo, round(time.monotonic()-start, 1), flush=True)
        result.append(r)
    ap = torch.cat(result).numpy()
    f = io.OUT/("mvp-"+tag+".npz")
    np.savez_compressed(f, ap_p=ap, class_id=ql.numpy(), source_id=src.numpy(),
                        photo_class=gl.numpy(), query_index=np.arange(len(src)), **diagnostics)
    base = json.loads((io.OUT/"zero.json").read_bytes())
    sources = [__file__, io.__file__, freeze.__file__, evaluate.__file__, metrics.__file__, *files]
    info = dict(split="sketchy_1", name=tag, seed=42, seen=0, commit=commit, frozen=logs,
                ap_p=ap.mean(0, dtype=np.float64).tolist(), coverage=io.COVERAGE,
                reference=base["sha256"], inputs=base["tensors"], checkpoint=io.visual.CHECKPOINT_SHA,
                sources={Path(x).relative_to(io.ROOT).as_posix(): io.sha(x) for x in sources},
                gpu=torch.cuda.get_device_name(), evaluation_seconds=time.monotonic()-start,
                sha256=io.sha(f))
    f.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print("ready", tag, info["ap_p"], info["sha256"], flush=True)


def encode(role, opfn):
    values, old, op, log = freeze.cached(role)
    a = old["attention"].cuda()
    g = old["edge"].cuda()
    out, diagnostics = [], []
    err = 0.
    for lo in range(0, len(a), 256):
        sl = slice(lo, lo+256)
        v = values[sl].cuda()
        base = freeze.pool(v, a[sl], op)
        err = max(err, float((F.normalize(base, dim=1)-old["visual"][sl].cuda()).abs().max()))
        desc, diag = opfn(v, a[sl], g[sl], op, base)
        out.append(F.normalize(desc, dim=1))
        diagnostics.append(diag.cpu())
    assert err < 1e-5, err
    log["pool_error"] = err
    y = torch.cat(out)
    torch.testing.assert_close(y.norm(dim=1), torch.ones_like(y[:, 0]), rtol=0, atol=1e-5)
    other = freeze.source("photo" if role == "sketch" else "sketch")[0]["visual"].cuda()
    x, y = (y, other) if role == "sketch" else (other, y)
    return lambda sl: x[sl] @ y.T, torch.cat(diagnostics).numpy(), log
