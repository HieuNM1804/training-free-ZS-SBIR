"""Predeclared test of word-dependent photo preference on the locked system."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cls_redistribution_control import study as ar
from tf_sbir import conditional_photo_offset as model, local_agreement_retrieval, reflected_retrieval
from tf_sbir.single_noun import geometry

data, original = ar.data, ar.primary
BRANCH = "research/conditional-photo-offset"
PLAN = ("Primary: estimate each noun's visual mean on the fixed seen bank. Subtract its "
        "photo-dependent visual affinity relative to its own conditional mean inside the "
        "word sum. No parameter. Compare original, uncentered affinity, global and permuted "
        "controls. Pilot then full only if primary increases mean paired AP and mean within-class "
        "source wins over original and permuted on the two splits. No alternative selected.")


def sources():
    return {**ar.sources(), **original.common.sources(Path(__file__), Path(model.__file__),
                      Path(local_agreement_retrieval.__file__), Path(reflected_retrieval.__file__))}


def extract(encoder, filters, paths, role):
    parts = defaultdict(list)
    for i, pixels in enumerate(ar.earlier.batches(paths)):
        patch = []
        def capture(layer, inputs, output):
            patch.append(original.model.read(encoder.reader, output[1:], filters))
        hook = encoder.reader.blocks[-2].register_forward_hook(capture)
        try:
            features = encoder.encode(pixels, role)
        finally:
            hook.remove()
        assert len(patch) == 1
        features["visual"] = patch[0]
        for k, v in features.items():
            parts[k].append(v)
        if i % 96 == 0:
            print("extracted", role, i, flush=True)
    return {k: torch.cat(v) for k, v in parts.items()}


@torch.inference_mode()
def run(split, commit, phase):
    data.setup()
    _, _, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
    ids = original.probe.pilot(paths["sketch"]) if phase == "pilot" else np.arange(len(ql))
    source = original.pilot.origin.previous.original.match(paths, ql, gl)[ids]
    raw, digest = original.common.capture.reference()
    bank = original.pilot.reference.bank
    rows = data.evaluate.read(original.pilot.reference.CACHE / "seen/rows.json")
    assert data.encode.rows_digest(rows) == bank.SEEN
    refs = [r for r in rows if r.split("/")[1] == "photo"]
    assert len(refs) == 4096 and [bank.row_id(p) for p in refs] == raw["ids"]
    checkpoint = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    encoder = local_agreement_retrieval.LocalAgreementRetrieval(checkpoint, data.base.REF/"anchors.pt")
    filters = original.model.filters(encoder.reader)
    anchors = extract(encoder, filters, refs, "photo")
    mu, white, _ = geometry(anchors["visual"].cpu())
    q = extract(encoder, filters, [paths["sketch"][i] for i in ids], "sketch")
    g = extract(encoder, filters, paths["photo"], "photo")
    assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
    for x in (anchors, q, g):
        x["visual"] = F.normalize((x["visual"]-mu) @ white, dim=-1)
        assert torch.isfinite(x["visual"]).all() and torch.isfinite(x["lexical"]).all()
    p, v = anchors["lexical"], anchors["visual"]
    means, effective = model.centroids(p, v)
    shuffled = torch.randperm(len(v), generator=torch.Generator().manual_seed(42))
    permuted, _ = model.centroids(p, v[shuffled])
    grand = v.mean(0, keepdim=True).expand_as(means)
    centered = model.offsets(p, v, means)
    error = (centered.double().sum(0)/p.double().sum(0)).abs().max()
    assert error < 1e-5
    photo = g["lexical"], g["visual"]
    corrections = {"conditional": model.offsets(*photo, means),
                   "permuted": model.offsets(*photo, permuted),
                   "global": model.offsets(*photo, grand),
                   "uncentered": model.offsets(*photo, means, False)}
    hist, results = defaultdict(list), {}
    for i in range(0, len(ids), 64):
        sl = slice(i, i+64)
        one = {key: val[sl] for key, val in q.items()}
        base = encoder.scores(one, g)
        kl = reflected_retrieval.gaussian.divergence(one["inverse"], one["logdet"],
                                                      g["covariance"], g["logdet"])
        likelihood = (-kl).exp()
        scores = {"original": base}
        for k, offset in corrections.items():
            scores[k] = model.adjust(base, one["lexical"], offset, likelihood)
        for name, score in scores.items():
            assert torch.isfinite(score).all()
            ap = data.metric(score, ql[ids[sl]], gl, split, canonical=i % 4096 == 0)
            diag = original.pilot.origin.rows(score, source[sl], ql[ids[sl]].cuda(), gl.cuda()).cpu()
            hist[name].append(torch.cat((ap, diag), 1))
        if i % 1024 == 0:
            print("queries", i, flush=True)
    arrays = dict(query_index=ids, class_id=ql[ids].numpy(), source_id=source.cpu().numpy(),
                  support=effective.cpu().numpy(), norms=means.norm(dim=1).cpu().numpy())
    for key, pieces in hist.items():
        z = arrays[key] = torch.cat(pieces).numpy()
        results[key] = dict(**original.summarize(z), win=float(z[:, 5].mean(dtype=float)))
        print(key, results[key], flush=True)
    f = data.OUT/f"{phase}-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, results=results, phase=phase, panel=len(ids),
        error=float(error), columns=("AP", "P", *original.pilot.origin.SINGLES),
        npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    p.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    args = p.parse_args()
    run(args.split, args.commit, args.phase)
