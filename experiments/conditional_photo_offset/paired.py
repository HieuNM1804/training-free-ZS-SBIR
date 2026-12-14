"""Test the effect of using pairs of different reference rows. All photos stay in the bank."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_photo_offset import study
from tf_sbir import paired_photo_offset as pair
from tf_sbir.single_noun import geometry

original, data, model = study.original, study.data, study.model
BRANCH, extract = study.BRANCH, study.extract
local_agreement_retrieval = study.local_agreement_retrieval
reflected_retrieval = study.reflected_retrieval
PLAN = ("Pilot. Evaluate the offset from two distinct draws of approved anchor row indices, "
        "allowing identical content. Test whether it reduces the conditional offset remaining "
        "out of sample between even and odd halves of the fixed reference set. Full scoring "
        "only if mean AP and within-class wins on the two splits beat both original and shuffled, "
        "and reference errors decrease. The single-axis interventions are diagnostics only.")


def sources():
    return {**study.sources(), **original.common.sources(Path(__file__), Path(pair.__file__))}


def holdout(words, features):
    out = []
    for i in range(2):
        x, y = slice(i, None, 2), slice(1-i, None, 2)
        mean, _ = model.centroids(words[x], features[x])
        params = pair.parameters(words[x], features[x])
        val, z = words[y], features[y]
        deviations = [model.offsets(val, z, mean), pair.offset(val, z, params)]
        out.append(torch.stack([u.double().sum(0)/val.double().sum(0) for u in deviations]))
    return torch.stack(out).cpu().numpy()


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
    centered = model.offsets(p, v, means)
    error = (centered.double().sum(0)/p.double().sum(0)).abs().max()
    assert error < 1e-5
    photo = g["lexical"], g["visual"]
    slope, intercept = pair.parameters(p, v)
    random_pair = pair.parameters(p, v[shuffled])
    reference_test = holdout(p, v)
    corrections = {"conditional": model.offsets(*photo, means),
                   "paired": pair.offset(*photo, (slope, intercept)),
                   "permuted": pair.offset(*photo, random_pair),
                   "slope": pair.offset(*photo, (slope, means.square().sum(1))),
                   "intercept": pair.offset(*photo, (means, intercept))}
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
                  holdout=reference_test, reference_intercept=intercept.cpu().numpy(),
                  support=effective.cpu().numpy(), norms=means.norm(dim=1).cpu().numpy())
    for key, pieces in hist.items():
        assert key not in arrays, key
        z = arrays[key] = torch.cat(pieces).numpy()
        results[key] = dict(**original.summarize(z), win=float(z[:, 5].mean(dtype=float)))
        print(key, results[key], flush=True)
    f = data.OUT/f"replay-{phase}-{split}.npz"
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
