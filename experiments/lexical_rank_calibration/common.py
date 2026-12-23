"""Identical B1, image similarities and official row order in every lexical comparison."""

from collections import defaultdict
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F

from experiments.patch_evidence_cancellation import capture
from experiments.query_cue_dependence import study as base
from experiments.text_visual_fusion import encode, evaluate


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results"
EXACT = Path("/kaggle/working/patch-evidence-cancellation/local-evidence")
SPLITS = ("sketchy_1", "sketchy_2")


def setup():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUT.mkdir(exist_ok=True)


def sources(*paths):
    files = (Path(__file__), Path(capture.__file__), Path(capture.method.__file__), Path(encode.__file__), *paths)
    return {**base.sources(), **{p.relative_to(ROOT).as_posix(): encode.sha(p) for p in files}}


def patches(paths, through, fields, batch=32):
    positions = defaultdict(list)
    for i, path in enumerate(paths):
        positions[path].append(i)
    seen = set()
    code = capture.signature()
    for n in range(through):
        rows = evaluate.read(base.CACHE / f"chunk-{n:04}.json")
        pairs = [(s, j) for s, p in enumerate(rows) for j in positions.get(p, ())]
        if not pairs:
            continue
        pack = torch.load(EXACT / f"{n:04}.pt", mmap=True, weights_only=True)
        assert tuple(pack["signature"]) == (encode.rows_digest(rows), code)
        for i in range(0, len(pairs), batch):
            src, dst = map(list, zip(*pairs[i:i + batch]))
            assert seen.isdisjoint(dst)
            seen.update(dst)
            yield dst, {k: pack["fields"][k][src].cuda().float() for k in fields}
    assert len(seen) == len(paths)


def prepare(split, phase):
    q, g, ql, gl, paths, cls, coverage, idx, meta, err = base.prepare(split, phase, 601, 10)
    through = evaluate.read(base.CACHE / split / "ready.json")["through_chunk"]
    qp = torch.empty_like(q["p"])
    for dst, part in patches([paths["sketch"][j] for j in idx], through, ("value_control_mix",), 256):
        qp[dst] = part["value_control_mix"]
    return q, g, qp, ql, gl, paths, cls, coverage, idx, meta, err, through


def metric(scores, qlabels, glabels, split, canonical=False):
    x = scores.cpu()
    mk, pk = (200, 200) if split == "sketchy_2" else (0, 100)
    values = evaluate.batched_metrics(x, qlabels, glabels, mk, pk)
    if canonical:
        reference = evaluate.evaluate_batch(list(zip(x, qlabels, strict=True)), glabels, mk, pk)
        assert (reference - values).abs().max() < 1e-6
    return values


def word_banks():
    f = ROOT / "baselines/text601_k8_sum/raw-text-bank.pt"
    assert encode.sha(f) == "c7ef4b484b47cac539b3127a4f19c7eda3ea48efd7892f4e7e761d43950a0b1e"
    return {k: F.normalize(x.float(), dim=1) for k, x in torch.load(f, weights_only=True, map_location="cuda").items()
            if k in ("source", "target")}


def ranks_with_weights(ranks, weights):
    return torch.zeros_like(ranks, dtype=weights.dtype).scatter_(1, ranks, weights.expand_as(ranks))


def source_photos(paths, gallery_prob):
    lookup = defaultdict(list)
    for i, p in enumerate(paths["photo"]):
        f = Path(p)
        lookup[(f.parent.name, f.stem)].append(i)
    refs = [lookup[(Path(p).parent.name, re.sub(r"-[0-9]+$", "", Path(p).stem))] for p in paths["sketch"]]
    assert all(refs)
    max_refs = max(map(len, refs))
    ids = torch.zeros((len(refs), max_refs), dtype=torch.long)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for i, group in enumerate(refs):
        ids[i, :len(group)] = torch.tensor(group)
        mask[i, :len(group)] = True
    reference = (gallery_prob[ids.cuda()] * mask.cuda()[:, :, None]).sum(1) / mask.sum(1).cuda()[:, None]
    return reference, ids.numpy(), mask.numpy()


def save(prefix, split, results, ql, gl, idx, classes, coverage, meta, hashes, extra, additional=None):
    a = {n: torch.cat(v).numpy() for n, v in results.items()}
    assert all(v.shape == (len(ql), 2) and np.isfinite(v).all() for v in a.values())
    f = OUT / f"{prefix}-{split}.npz"
    np.savez_compressed(f, **a, **(additional or {}), query_index=idx, class_id=ql.numpy())
    scores = {n: (100 * v.mean(0, dtype=np.float64)).tolist() for n, v in a.items()}
    encode.write_json(f.with_suffix(".json"), {"split": split, "scores": scores, "sources": hashes,
            "queries": len(ql), "photos": len(gl), "coverage": coverage, "classes": classes,
            "seed": 42, "hardware": torch.cuda.get_device_name(), "bank": meta["bank_sha256"],
            "anchors": 4096, "npz_sha256": encode.sha(f), **extra})
    print(split, sorted([(round(v[0], 4), n) for n, v in scores.items()], reverse=True)[:6], flush=True)
