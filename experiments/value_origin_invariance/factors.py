"""Which terms explain the change under a common offset? No selection of any cell."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.value_origin_invariance import study
from tf_sbir import value_origin_factors as model

original, data = study.original, study.data
local_agreement_retrieval, BRANCH = study.local_agreement_retrieval, study.BRANCH
PLAN = ("Diagnostic only. Decompose the effect of a change of value origin into a common "
        "radius-direction covariance, a sample-specific radius times a fixed vector, and "
        "the reference whitener. Attribute using all six orders, including interactions. "
        "Test whether the sample-specific term contributes the largest absolute effect "
        "on visual AP when comparing the two opposite origins. No tuning or transfer.")


def sources():
    return {**study.sources(), **original.common.sources(Path(__file__), Path(model.__file__))}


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
    query_paths = [paths["sketch"][i] for i in ids]
    anchors, offset, aerr = study.extract(encoder, filters, refs, "photo")
    q, b, qerr = study.extract(encoder, filters, query_paths, "sketch")
    g, c, gerr = study.extract(encoder, filters, paths["photo"], "photo")
    assert torch.equal(b, offset) and torch.equal(c, offset)
    params = model.split_reference(anchors["raw"], offset)
    _, za, e0 = model.factor(anchors["raw"], params)
    vq, zq, e1 = model.factor(q["raw"], params)
    vg, zg, e2 = model.factor(g["raw"], params)
    errors = torch.cat((torch.stack((aerr, qerr, gerr)).amax(0), torch.stack((e0, e1, e2)).amax(0)))
    assert errors.max() < 1e-4, errors
    assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
    print("offset", offset.norm().item(), "errors", errors.tolist(), flush=True)
    hist = defaultdict(list)
    for i in range(0, len(ids), 64):
        sl = slice(i, i+64)
        one = {k: v[sl] for k, v in q.items()}
        for tag in vq:
            one["visual"] = vq[tag][sl]
            g["visual"] = vg[tag]
            scores = {"visual": one["visual"] @ g["visual"].T, "combined": encoder.scores(one, g)}
            for kind, score in scores.items():
                assert torch.isfinite(score).all()
                ap = data.metric(score, ql[ids[sl]], gl, split, canonical=i%4096 == 0)
                diag = original.pilot.origin.rows(score, source[sl], ql[ids[sl]].cuda(), gl.cuda()).cpu()
                hist[tag+"_"+kind].append(torch.cat((ap, diag), 1))
    arrays = dict(sketch=zq.cpu().numpy(), photo=zg.cpu().numpy(), seen=za.cpu().numpy(), query_index=ids, class_id=ql[ids].numpy(), source_id=source.cpu().numpy())
    results = {}
    for key, pieces in hist.items():
        z = arrays[key] = torch.cat(pieces).numpy()
        results[key] = dict(**original.summarize(z), win=float(z[:, 5].mean(dtype=float)))
        print(key, results[key], flush=True)
    f = data.OUT/f"factors-{phase}-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, results=results, error=errors.tolist(), phase=phase,
        offset=offset.norm().item(), keys=list(vq),
        panel=len(ids), columns=("AP", "P", *original.pilot.origin.SINGLES), npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    p.add_argument("phase", choices=("pilot",), default="pilot", nargs="?")
    args = p.parse_args()
    run(args.split, args.commit, args.phase)
