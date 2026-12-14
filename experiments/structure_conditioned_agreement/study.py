"""Test the hypothesis that structural agreement indicates shared rather than independent noun draws."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_photo_offset import study as prev
from tf_sbir import structure_conditioned_agreement as model, patch_relation_retrieval
from tf_sbir.single_noun import geometry

original, data, ar = prev.original, prev.data, prev.ar
local_agreement_retrieval = prev.local_agreement_retrieval
BRANCH = "research/structure-conditioned-agreement"
PLAN = ("Primary 0-to-8 relation-conditioned coupling changes only the dependence of two noun "
        "draws with the locked marginals. Gating is the fraction of residual structural energy "
        "explained by the best nonnegative scalar projection. Controls: unconditional maximal "
        "agreement, opposite depth, same depth, and a previous Gaussian product. Pilot advance "
        "requires higher mean AP and source wins than original and opposite, both pilots above "
        "75 AP, and no more total misses than original. Do not select a control or adjust scale.")


def sources():
    return {**prev.sources(), **original.common.sources(Path(__file__), Path(model.__file__),
                                                      Path(patch_relation_retrieval.__file__))}


def encode(encoder, filters, paths, role, relations):
    out = defaultdict(list)
    for i, pixels in enumerate(ar.earlier.batches(paths)):
        levels = []
        def first(layer, inputs, output):
            levels.append(output[:, 1:])
        def middle(layer, inputs, output):
            levels.append(output[1:].transpose(0, 1))
        def last(layer, inputs, output):
            levels.append(original.model.read(encoder.reader, output[1:], filters))
        handles = [encoder.reader.visual.ln_pre.register_forward_hook(first),
                   encoder.reader.blocks[7].register_forward_hook(middle),
                   encoder.reader.blocks[-2].register_forward_hook(last)]
        try:
            features = encoder.encode(pixels, role)
        finally:
            for h in handles:
                h.remove()
        assert len(levels) == 3
        features["visual"] = levels[2]
        for depth, patches in zip(("early", "deep"), levels[:2], strict=True):
            features[depth] = patch_relation_retrieval.relation_code(patches, relations)
        for k, v in features.items():
            out[k].append(v)
        if i % 96 == 0:
            print("features", role, i, flush=True)
    return {k: torch.cat(v) for k, v in out.items()}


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
    relations = patch_relation_retrieval.PatchRelations(device='cuda')
    anchors = prev.extract(encoder, filters, refs, "photo")
    mu, white, _ = geometry(anchors["visual"].cpu())
    q = encode(encoder, filters, [paths["sketch"][i] for i in ids], "sketch", relations)
    g = encode(encoder, filters, paths["photo"], "photo", relations)
    assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
    for x in (anchors, q, g):
        x["visual"] = F.normalize((x["visual"]-mu) @ white, dim=-1)
        assert torch.isfinite(x["visual"]).all() and torch.isfinite(x["lexical"]).all()
    hist, results, errors, fractions = defaultdict(list), {}, [], []
    for i in range(0, len(ids), 64):
        sl = slice(i, i+64)
        one = {k: v[sl] for k, v in q.items()}
        kl = prev.reflected_retrieval.gaussian.divergence(one["inverse"], one["logdet"],
                                                           g["covariance"], g["logdet"])
        t = one["point"] @ g["point"].T
        v = one["visual"] @ g["visual"].T
        geom = ((t+v)/2)*(-kl).exp()
        p, r = one["lexical"], g["lexical"]
        independent, maximum = p @ r.T, model.maximal(p, r)
        cosine = one["early"] @ g["deep"].T
        prob = model.explained(one["early"], g["deep"])
        reverse = model.explained(one["deep"], g["early"])
        symmetric = model.explained(one["deep"], g["deep"])
        joint = model.conditional(independent, maximum, prob)
        errors.append(torch.stack(((independent-maximum).clamp_min(0).max(),
                                   (maximum-1).clamp_min(0).max(), (joint-maximum).clamp_min(0).max(),
                                   (geom*independent-encoder.scores(one, g)).abs().max())))
        scores = dict(original=independent*geom, paired=joint*geom, maximal=maximum*geom,
                      reversed=model.conditional(independent, maximum, reverse)*geom,
                      symmetric=model.conditional(independent, maximum, symmetric)*geom,
                      gaussian=(independent*geom)*(cosine-1).exp())
        for key, score in scores.items():
            assert torch.isfinite(score).all()
            ap = data.metric(score, ql[ids[sl]], gl, split, canonical=i%4096 == 0)
            diag = original.pilot.origin.rows(score, source[sl], ql[ids[sl]].cuda(), gl.cuda()).cpu()
            hist[key].append(torch.cat((ap, diag), 1))
        # Summaries after scoring only. Do not use class IDs or partner scores in the rule.
        fractions.append(torch.stack([original.pilot.origin.rows(z, source[sl], ql[ids[sl]].cuda(), gl.cuda())[:, :3]
                                      for z in (prob, reverse, symmetric, independent, maximum, joint)], 1).cpu())
        if i % 512 == 0:
            print("queries", i, flush=True)
    arrays = dict(query_index=ids, class_id=ql[ids].numpy(), source_id=source.cpu().numpy(),
                  measurements=torch.cat(fractions).numpy())
    for key, pieces in hist.items():
        assert key not in arrays
        z = arrays[key] = torch.cat(pieces).numpy()
        results[key] = dict(**original.summarize(z), win=float(z[:, 5].mean(dtype=float)))
        print(key, results[key], flush=True)
    peak = torch.stack(errors).amax(0)
    assert peak.max() < 1e-5
    f = data.OUT/f"{phase}-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, results=results, error=peak.tolist(), phase=phase,
        panel=len(ids), stats=("explained", "reversed", "symmetric", "independent", "maximal", "joint"),
        columns=("AP", "P", *original.pilot.origin.SINGLES), npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    p.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    args = p.parse_args()
    run(args.split, args.commit, args.phase)
