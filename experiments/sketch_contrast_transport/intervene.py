"""Localize the rank-one effect without selecting a layer or changing the model."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.structure_conditioned_agreement import study as setup

from experiments.sketch_contrast_transport import study as earlier
from tf_sbir import sketch_contrast_intervention as model, patch_relation_retrieval
from tf_sbir.single_noun import geometry

prev = setup.prev
original, data, ar = prev.original, prev.data, prev.ar
local_agreement_retrieval = prev.local_agreement_retrieval
BRANCH = "research/sketch-contrast-transport"
PLAN = ("On each of the eight native prefixes interfere only once with the direct write and "
        "propagate the result. Compare dropping the input contrast with dropping a permutation, "
        "matching the retained energy by isotropic shrinkage or reflecting instead of dropping. "
        "Expect the unweighted average visual AP loss to exceed both shrinkage and permutation "
        "loss and to persist with reflection. Measure layout wins separately. No selection.")


def sources():
    return {**earlier.sources(), **original.common.sources(Path(__file__), Path(model.__file__))}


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
    query_paths = [paths["sketch"][i] for i in ids]
    q = setup.encode(encoder, filters, query_paths, "sketch", relations)
    g = setup.encode(encoder, filters, paths["photo"], "photo", relations)
    stream = defaultdict(list)
    ratios, errors = [], []
    for i, pixels in enumerate(ar.earlier.batches(query_paths)):
        changes, fractions, err = model.trace(encoder.reader, pixels, filters, relations)
        for key, (v, r) in changes.items():
            stream[key+"_visual"].append(v)
            stream[key+"_layout"].append(r)
        ratios.append(fractions.cpu())
        errors.append(err)
        if i%4 == 0:
            print("sketch interventions", i, err.item(), flush=True)
    active = ("native", *changes)
    stream = {key: torch.cat(batch) for key, batch in stream.items()}
    stream.update(native_visual=q["visual"], native_layout=q["deep"])
    err = [torch.stack(errors).max().item()]
    assert max(err) < 1e-4
    assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
    def normalize(x):
        return F.normalize((x-mu) @ white, dim=-1)
    g["visual"] = normalize(g["visual"])
    visuals = {k: normalize(stream[k+"_visual"]) for k in active}
    hist = defaultdict(list)
    for tag in active:
        for i in range(0, len(ids), 64):
            sl = slice(i, i+64)
            for kind, score in (("layout", stream[tag+"_layout"][sl] @ g["deep"].T),
                                ("visual", visuals[tag][sl] @ g["visual"].T)):
                assert torch.isfinite(score).all()
                diag = original.pilot.origin.rows(score, source[sl], ql[ids[sl]].cuda(), gl.cuda()).cpu()
                if kind == "visual":
                    ap = data.metric(score, ql[ids[sl]], gl, split, canonical=i==0)
                    diag = torch.cat((ap, diag), 1)
                hist[tag+"_"+kind].append(diag)
        print("scored", tag, flush=True)
    arrays = dict(ratio=torch.cat(ratios).numpy(), query_index=ids, class_id=ql[ids].numpy(), source_id=source.cpu().numpy())
    results = {}
    for key, pieces in hist.items():
        z = arrays[key] = torch.cat(pieces).numpy()
        results[key] = (dict(**original.summarize(z), win=float(z[:, 5].mean(dtype=float))) if key.endswith("visual")
                        else dict(source=int((z[:, -2]<11).sum()), win=float(z[:, 3].mean(dtype=float))))
        print(key, results[key], flush=True)
    f = data.OUT/f"single-{phase}-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, results=results, error=err, phase=phase,
        panel=len(ids), columns=dict(visual=("AP", "P", *original.pilot.origin.SINGLES), layout=original.pilot.origin.SINGLES), npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    p.add_argument("phase", choices=("pilot",), default="pilot", nargs="?")
    args = p.parse_args()
    run(args.split, args.commit, args.phase)
