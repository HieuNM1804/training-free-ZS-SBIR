"""Separate shared spatial preferences from content-specific key responses of the same query shift."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.structure_conditioned_agreement import study as setup

from experiments.contrast_query_constraint import study as earlier
from tf_sbir import contrast_reference_direction as donors
from tf_sbir import query_key_dependence as model, patch_relation_retrieval
from tf_sbir.single_noun import geometry

prev = setup.prev
original, data, ar = prev.original, prev.data, prev.ar
local_agreement_retrieval = prev.local_agreement_retrieval
BRANCH = "research/query-key-dependence"
PLAN = ("Do the gains from a common seen-photo shift require image-specific keys? "
        "Factor the centered sketch logit change into four parts by crossing the fixed "
        "seen-photo mean key map and key deviations with common and residual shifts. "
        "Hypothesis: the constant spatial map and its interaction with sketch key deviations "
        "both contribute positive mean visual AP. Compare all 24 orders and grouped effects. "
        "Keep same gallery and same reference whitening. No change to the lock, no selection.")


def sources():
    return {**earlier.sources(), **original.common.sources(Path(__file__), Path(model.__file__), Path(donors.__file__))}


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
    shifts, key_sum = [], None
    for pixels in ar.earlier.batches(refs):
        keys, _, start, end = donors.components(encoder.reader, pixels)
        k = keys.double().sum(0)
        key_sum = k if key_sum is None else key_sum+k
        shifts.append(start-end)
    avg = torch.cat(shifts).mean(0)
    kref = key_sum/len(refs)
    anchors = prev.extract(encoder, filters, refs, "photo")
    mu, white, _ = geometry(anchors["visual"].cpu())
    query_paths = [paths["sketch"][i] for i in ids]
    q = setup.encode(encoder, filters, query_paths, "sketch", relations)
    g = setup.encode(encoder, filters, paths["photo"], "photo", relations)
    acts, fractions, errors = [], [], []
    for pixels in ar.earlier.batches(query_paths):
        v, f, e = model.extract(encoder.reader, pixels, filters, avg, kref)
        acts.append(v)
        fractions.append(f.cpu())
        errors.append(e)
    raw = torch.cat(acts, dim=1)
    err = torch.stack(errors).amax(0).tolist()+[(raw[-1]-q["visual"]).abs().max().item()]
    assert max(err) < 1e-4
    assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
    def normalize(x):
        return F.normalize((x-mu) @ white, dim=-1)
    g["visual"] = normalize(g["visual"])
    visuals = {k: normalize(v) for k, v in zip(model.PATHS, raw, strict=True)}
    hist = defaultdict(list)
    for i in range(0, len(ids), 64):
        sl = slice(i, i+64)
        one = {k: v[sl] for k, v in q.items()}
        for tag in model.PATHS:
            one["visual"] = visuals[tag][sl]
            scores = {"visual": one["visual"] @ g["visual"].T, "combined": encoder.scores(one, g)}
            for kind, score in scores.items():
                assert torch.isfinite(score).all()
                ap = data.metric(score, ql[ids[sl]], gl, split, canonical=i%4096 == 0)
                diag = original.pilot.origin.rows(score, source[sl], ql[ids[sl]].cuda(), gl.cuda()).cpu()
                hist[tag+"_"+kind].append(torch.cat((ap, diag), 1))
    arrays = dict(gram=torch.cat(fractions).numpy(), query_index=ids, class_id=ql[ids].numpy(), source_id=source.cpu().numpy())
    results = {}
    for key, pieces in hist.items():
        z = arrays[key] = torch.cat(pieces).numpy()
        results[key] = dict(**original.summarize(z), win=float(z[:, 5].mean(dtype=float)))
        print(key, results[key], flush=True)
    f = data.OUT/f"interactions-{phase}-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, results=results, error=err, phase=phase,
        panel=len(ids), columns=("AP", "P", *original.pilot.origin.SINGLES), npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    p.add_argument("phase", choices=("pilot",), default="pilot", nargs="?")
    args = p.parse_args()
    run(args.split, args.commit, args.phase)
