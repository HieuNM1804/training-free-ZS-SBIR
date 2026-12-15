"""Audit source exchange for shared names, distinguish semantic neighbors and other names."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_photo_offset import study as prev
from tf_sbir import residual_word_evidence, residual_word_exchange as model
from tf_sbir.single_noun import geometry

original, data, ar = prev.original, prev.data, prev.ar
local_agreement_retrieval = prev.local_agreement_retrieval
BRANCH = "research/residual-word-evidence"
PLAN = ("Follow up the within-word source contrast after failure of the category pilot. "
        "For distinct source pairs within class restrict first to a shared dominant term in "
        "all four matches. Separately hold out the shared sketch-only top term without "
        "conditioning eligibility on photo responses. Require above-chance pair assignment "
        "for residual BC outside both prompt directions plus improvement over whole BC "
        "in assignment and individual wins on each split and both masks, first on the "
        "nonpilot-source subset and also overall, to motivate a paired source mechanism. "
        "Do not use pairs in scoring, tune a score or retest the category proposal here.")


def sources():
    return {**prev.sources(), **original.common.sources(Path(__file__), Path(model.__file__), Path(residual_word_evidence.__file__))}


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
    anchors = prev.extract(encoder, filters, refs, "photo")
    mu, white, _ = geometry(anchors["visual"].cpu())
    g = prev.extract(encoder, filters, paths["photo"], "photo")
    g["visual"] = F.normalize((g["visual"]-mu) @ white, dim=-1)
    paths_q = [paths["sketch"][i] for i in ids]
    queries = prev.extract(encoder, filters, paths_q, "sketch")
    queries["visual"] = F.normalize((queries["visual"]-mu) @ white, dim=-1)
    hist, scores = [], []
    for i in range(0, len(ids), 64):
        sl = slice(i, i+64)
        q = {k: item[sl] for k, item in queries.items()}
        score = encoder.scores(q, g)
        labels = ql[ids[sl]]
        ap = data.metric(score, labels, gl, split, canonical=i%4096 == 0)
        diag = original.pilot.origin.rows(score, source[sl], labels.cuda(), gl.cuda()).cpu()
        hist.append(torch.cat((ap, diag), 1))
        scores.append(score.cpu())
        if i % 2048 == 0:
            print("queries", i, flush=True)
    assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
    z, locked = torch.cat(hist).numpy(), torch.cat(scores)
    del scores
    pilot = original.probe.pilot(paths["sketch"])
    other = ~torch.isin(source, source[pilot])
    frame = model.planes(encoder.nouns.draw, encoder.nouns.photo)
    arrays = dict(query_index=ids, class_id=ql[ids].numpy(), source_id=source.cpu().numpy(),
                  original=z, other=other.cpu().numpy())
    reports, counts = [], []
    assert torch.equal(gl[source.cpu()], ql)
    for label in range(len(classes)):
        loc = torch.nonzero(ql==label).flatten()
        src = source[loc]
        n, row = model.analyze(queries["lexical"][loc], g["lexical"][src],
                               locked[loc[:, None], src.cpu()[None]].cuda(),
                               src.cuda(), other[loc].cuda(), frame)
        reports.append(row.cpu())
        counts.append(n.cpu())
        if label%5==0:
            print("class", label, n.tolist(), flush=True)
    records = arrays["exchange"] = torch.stack(reports).numpy()
    arrays["counts"] = torch.stack(counts).numpy()
    totals = records.sum(0)
    print("panel sizes", totals[:, :, 0], flush=True)
    f = data.OUT/f"exchange-{phase}-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, phase=phase, panel=len(ids),
        totals=totals.tolist(), counts=arrays["counts"].sum(0).tolist(),
        original=original.summarize(z), strata=model.STRATA, columns=model.FIELDS,
        metrics=model.METRICS, panels=("full", "nonpilot_source"), npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    p.add_argument("--phase", choices=("full",), default="full")
    args = p.parse_args()
    run(args.split, args.commit, args.phase)
