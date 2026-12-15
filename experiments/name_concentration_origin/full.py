"""Replicate the spread contrast on the remaining sources and localize its AP contribution."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_photo_offset import study as prev
from tf_sbir import name_concentration_origin as parent, name_concentration_intervention as model, name_selection_audit
from tf_sbir.single_noun import geometry

original, data, ar = prev.original, prev.data, prev.ar
local_agreement_retrieval = prev.local_agreement_retrieval
BRANCH = "research/name-concentration-origin"
PLAN = ("After pilot, test the spread at the two endpoints. Four cells cross sketch spread "
        "with the other three factors jointly. Expect the locked spread to increase the "
        "sketch-minus-photo discrepancy and raise official mean AP in the locked order/shape "
        "and source-disjoint panels of both splits. Check native order/shape separately. "
        "Compute diagnostic prefix and full precision sums only after ranking. Test how much "
        "of the difference in the two full-panel AP effects is due to the cutoff rule. "
        "Cross both attribution orders, and repeat for the identical shared sketch rows. "
        "Check the query path manifests of the overlapping classes. No change to the "
        "official evaluator and no selection of a new score or configuration.")
KEYS = ("arm00", "arm01", "arm14", "arm15")


def sources():
    return {**prev.sources(), **original.common.sources(Path(__file__), Path(model.__file__), Path(parent.__file__), Path(name_selection_audit.__file__))}


@torch.inference_mode()
def run(split, commit, phase):
    data.setup()
    nq, ng, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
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
    anchors = prev.extract(encoder, filters, refs, "photo")
    mu, white, _ = geometry(anchors["visual"].cpu())
    g = prev.extract(encoder, filters, paths["photo"], "photo")
    g["visual"] = F.normalize((g["visual"]-mu) @ white, dim=-1)
    paths_q = [paths["sketch"][i] for i in ids]
    queries = prev.extract(encoder, filters, paths_q, "sketch")
    queries["visual"] = F.normalize((queries["visual"]-mu) @ white, dim=-1)
    hist, parts, errors = defaultdict(list), defaultdict(list), []
    for i in range(0, len(ids), 64):
        sl = slice(i, i+64)
        q = {k:item[sl] for k,item in queries.items()}
        raw = 100*(nq["native"][ids[sl]]@encoder.nouns.draw.T)
        terms = model.hybrids(raw, q["lexical"])
        terms[-1] = q["lexical"]
        terms[0] = raw.softmax(1)
        scores = {key:encoder.scores(dict(q, lexical=terms[int(key[-2:])]), g) for key in KEYS}
        labels = ql[ids[sl]]
        for key, score in scores.items():
            ap = data.metric(score, labels, gl, split, canonical=i%4096==0)
            diag = original.pilot.origin.rows(score, source[sl], labels.cuda(), gl.cuda()).cpu()
            hist[key].append(torch.cat((ap, diag), 1))
            # Independent accounting after the official scores. Keep the original topk tie rules.
            raw_score = score.cpu()
            z = ((raw_score+1)*.5).clamp(min=torch.finfo(raw_score.dtype).eps, max=1.)
            sums = []
            for length in (len(gl), 200):
                hit = gl[z.topk(length, dim=1).indices]==labels[:, None]
                weight = hit.cumsum(1)/torch.arange(1, length+1, dtype=torch.double)
                sums.extend([(hit*weight).sum(1), hit.sum(1)])
            a = torch.stack(sums, 1)
            j = 2 if split=="sketchy_2" else 0
            errors.append(float((ap[:, 0]-a[:, j]/a[:, j+1].clamp_min(1)).abs().max()))
            parts[key].append(a)
        if i%2048==0:
            print("queries", i, flush=True)
    assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
    assert max(errors)<1e-6
    manifests = {}
    for j, name in enumerate(classes):
        rows = [paths["sketch"][i] for i in (ql==j).nonzero().flatten().tolist()]
        manifests[name] = data.encode.rows_digest(rows)
    arrays = dict(query_index=ids, class_id=ql[ids].numpy(), source_id=source.cpu().numpy())
    results = {}
    for key, values in hist.items():
        z = arrays[key] = torch.cat(values).numpy()
        arrays[key+"_sums"] = torch.cat(parts[key]).numpy()
        results[key] = dict(**original.summarize(z), win=float(z[:, 5].mean(dtype=float)))
        print(key, results[key], flush=True)
    f = data.OUT/f"spread-{phase}-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, phase=phase, panel=len(ids),
        results=results, keys=KEYS, paths_sha=manifests, error=max(errors),
        columns=("AP", "P", *original.pilot.origin.SINGLES), npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    p.add_argument("--phase", choices=("full",), default="full")
    args = p.parse_args()
    run(args.split, args.commit, args.phase)
