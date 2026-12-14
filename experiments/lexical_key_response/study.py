"""Can sketch-specific key response move word support without changing the native logit mean?"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_photo_offset import study as prev
from tf_sbir import lexical_key_response as model
from tf_sbir.single_noun import geometry

original, data, ar = prev.original, prev.data, prev.ar
local_agreement_retrieval = prev.local_agreement_retrieval
BRANCH = "research/lexical-key-response"
PLAN = ("Transfer the sketch-specific key response to patch mass for lexical readout. "
        "Retain the original marginal mass of each head and the mean CLIP embedding. "
        "Only the response may advance. Require pilot combined AP above 75 on each split, "
        "mean AP higher than native, prior and permuted, and no increase in total zero-hit "
        "queries. Separate mass and mean interventions, unconstrained tilt, opposite sign "
        "and complete shift are diagnostics only. Same B1 points, V, covariance and photos.")


def sources():
    return {**prev.sources(), **original.common.sources(Path(__file__), Path(model.__file__))}


def sketch(encoder, filters, pixels, bank, start):
    capture = []
    def last(layer, inputs, output):
        capture.append(model.reference(encoder.reader, output))
        capture.append(original.model.read(encoder.reader, output[1:], filters))
    hook = encoder.reader.blocks[-2].register_forward_hook(last)
    try:
        c, m, u, _, mass, total, values, cov = encoder._read(pixels)
    finally:
        hook.remove()
    assert len(capture) == 2
    responsibility, fields = model.logits(*capture[0], bank, start)
    reflected, _ = local_agreement_retrieval.routes.candidate(encoder.fiber, c, m, "exchange")
    prior = encoder.nouns.prior(reflected, 601, 10).float()
    inputs = (u, reflected, prior, mass, total, values, encoder.nouns.draw)
    fields, energy, err = model.transport(*inputs, responsibility, fields)
    replay = local_agreement_retrieval.local_agreement(*inputs)
    delta = (replay-fields["native"]).abs().max()
    point = F.normalize(encoder.nouns.prior(reflected, 601, 30).float() @ encoder.nouns.dual_atoms)
    base = dict(visual=capture[1], point=point, inverse=cov[1].cuda(), logdet=cov[2].cuda())
    return base, fields, energy, torch.cat((delta[None], err))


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
    cache = []
    def save(layer, inputs, output):
        q, k = model.reference(encoder.reader, output)
        cache.append((q.double().sum(0), k[:, :, 1:].double().sum(0), len(q)))
    hook = encoder.reader.blocks[-2].register_forward_hook(save)
    try:
        anchors = prev.extract(encoder, filters, refs, "photo")
    finally:
        hook.remove()
    assert sum(row[2] for row in cache) == len(refs)
    reference = tuple(torch.stack([row[i] for row in cache]).sum(0)/len(refs) for i in (0, 1))
    visual = encoder.reader.visual
    initial = visual.ln_pre(visual.class_embedding+visual.positional_embedding[0])
    layer = encoder.reader.blocks[-1]
    att = layer.attn
    start = F.linear(layer.ln_1(initial), att.in_proj_weight.chunk(3)[0],
                     att.in_proj_bias.chunk(3)[0]).reshape(att.num_heads, -1)
    mu, white, _ = geometry(anchors["visual"].cpu())
    g = prev.extract(encoder, filters, paths["photo"], "photo")
    g["visual"] = F.normalize((g["visual"]-mu) @ white, dim=-1)
    paths_q = [paths["sketch"][i] for i in ids]
    hist, results, energies, errors = defaultdict(list), {}, [], []
    for j, images in enumerate(ar.earlier.batches(paths_q)):
        i = 64*j
        sl = slice(i, i+len(images))
        q, fields, energy, err = sketch(encoder, filters, images, reference, start)
        assert err.max() < 1e-5 and torch.isfinite(energy).all()
        assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
        energies.append(energy.cpu())
        errors.append(err)
        q["visual"] = F.normalize((q["visual"]-mu) @ white, dim=-1)
        scores = {k: encoder.scores(dict(**q, lexical=value), g) for k, value in fields.items()}
        for name, score in scores.items():
            assert torch.isfinite(score).all()
            ap = data.metric(score, ql[ids[sl]], gl, split, canonical=i % 4096 == 0)
            diag = original.pilot.origin.rows(score, source[sl], ql[ids[sl]].cuda(), gl.cuda()).cpu()
            hist[name].append(torch.cat((ap, diag), 1))
        if i % 1024 == 0:
            print("queries", i, flush=True)
    arrays = dict(query_index=ids, class_id=ql[ids].numpy(), source_id=source.cpu().numpy(),
                  energy=torch.cat(energies).numpy())
    for key, pieces in hist.items():
        z = arrays[key] = torch.cat(pieces).numpy()
        results[key] = dict(**original.summarize(z), win=float(z[:, 5].mean(dtype=float)))
        print(key, results[key], flush=True)
    f = data.OUT/f"support-{phase}-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, results=results, phase=phase, panel=len(ids),
        keys=list(results), error=torch.stack(errors).amax(0).tolist(), columns=("AP", "P", *original.pilot.origin.SINGLES),
        npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    p.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    args = p.parse_args()
    run(args.split, args.commit, args.phase)
