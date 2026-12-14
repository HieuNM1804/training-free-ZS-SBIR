"""Test the independent Gaussian structural observation assumption against the fixed retrieval scores."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.layernorm_fiber import common, routes
from experiments.local_lexical_agreement import study as lexical, full
from experiments.patch_relation_geometry import study
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch


data = common.data


def sources():
    return {**study.sources(), **full.sources(), **common.sources(Path(__file__))}


def inputs(split):
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "full")
    src = study.original.match(paths, ql, gl)
    ref = common.capture.reference()[0]
    reader = common.capture.reader()
    memory = NounMatch(data.ROOT/"baselines/text601_k8_sum", ref)
    fiber = Fiber(reader)
    a, _ = routes.tables(fiber, memory, q, memory.draw, "source", "exchange")
    b, _ = routes.tables(fiber, memory, g, memory.photo, "target", "exchange")
    out, replay = lexical.pool(q, paths["sketch"], reader, fiber, memory)
    text = data.base.historical()(memory.b1, q["u"], 601, 30.)
    state = {"u": q["u"], "v": q["v"], "t": a["t"], "lex": out[full.PRIMARY], "text": text}
    g = {"u": g["u"], "v": g["v"], "h": b["h"], "lex": b["lex"]}
    return state, g, cov, src, ql, gl, paths, cls, coverage, idx, meta, err, replay


def similarities(q, g, cov, sl):
    text, visual, w, like = common.similarities(q, g, cov, sl)
    b1 = q["text"][sl] @ g["u"].T
    return {"b1": b1, "local": w*(((text+visual)/2)*like)}


def score_pair(x, n, sl):
    # For two unit means and identity covariance the KL is exactly 1 - cosine.
    return (x[:n][sl] @ x[n:].T - 1).exp()


@torch.inference_mode()
def run(split, commit):
    data.setup()
    q, g, cov, src, ql, gl, paths, cls, coverage, idx, meta, err, replay = inputs(split)
    features = study.load(paths["sketch"]+paths["photo"], split)
    n = len(ql)
    candidates = ("joint", "null", "cka")
    graphs = {key: features[key] for key in candidates}
    del features
    # All full-gallery queries receive the same configuration. No source ID enters it.
    fields, results = {"class_id": ql.numpy(), "query_index": idx, "source_id": src.cpu().numpy()}, {}
    for root in ("b1", "local"):
        base = torch.cat([similarities(q, g, cov, slice(i, i+128))[root] for i in range(0, n, 128)])
        for name in ("original", *candidates):
            tag = root+"_"+name
            scores = base if name == "original" else base * torch.cat([
                score_pair(graphs[name], n, slice(i, i+128)) for i in range(0, n, 128)])
            assert torch.isfinite(scores).all() and scores.abs().max() <= 1+1e-5
            # The source-photo check follows scoring and retains every gallery row.
            row = study.original.singles(scores, src, ql.cuda(), gl.cuda(), torch.zeros(len(gl), device="cuda"))
            vals = []
            for i in range(0, n, 64):
                sl = slice(i, i+64)
                vals.append(data.metric(scores[sl], ql[sl], gl, split, canonical=i % 4096 == 0))
            fields[tag] = torch.cat(vals).numpy()
            fields[tag+"_single"] = row[:, 3:8].cpu().numpy()
            results[tag] = dict(metrics=(fields[tag].mean(0, dtype=float)*100).tolist(),
                                source=fields[tag+"_single"].mean(0, dtype=float).tolist(),
                                misses=int((fields[tag][:, 1] == 0).sum()))
            print(tag, results[tag], flush=True)
            del scores
        del base
    path = data.OUT / f"cross-{split}.npz"
    np.savez_compressed(path, **fields)
    data.encode.write_json(path.with_suffix(".json"), dict(split=split, classes=cls, coverage=coverage,
        sources=sources(), results=results, bank=meta["bank_sha256"], queries=n, photos=len(gl), replay=replay,
        b1_error=err, columns=study.original.SINGLES[3:8], device=torch.cuda.get_device_name(),
        branch="research/patch-relation-geometry", commit=commit, npz_sha256=data.encode.sha(path),
        assumption="Independent Gaussian with unit covariance. No tuning of structural strength.",
        evaluator_check="64 rows per 4096 plus first 64, batched TorchMetrics equivalent for all."))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
