"""Audit AP numerators, boundary events and the baseline's strongest competing photos."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_photo_offset import study as prev
from tf_sbir import word_preference_null as model, visual_word_choice, word_rank_effect as rank
from tf_sbir.single_noun import geometry

original, data, ar = prev.original, prev.data, prev.ar
local_agreement_retrieval = prev.local_agreement_retrieval
BRANCH = "research/word-disagreement"
PLAN = ("Use each split's official query ranking and AP cutoff. Exact decomposition into "
        "shared positive order statistics, cutoff transitions, and change of denominator. "
        "Compare the log lexical advantage for all positives vs all negatives with the same "
        "contrast within the best K positives and K negatives as ranked by the unchanged "
        "baseline. Expect the large apparent benefit of the visual term to be smaller for "
        "these strong competitors. K is the official precision window. Label audit only.")


def sources():
    return {**prev.sources(), **original.common.sources(Path(__file__), Path(model.__file__), Path(visual_word_choice.__file__), Path(rank.__file__))}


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
    anchors["visual"] = F.normalize((anchors["visual"]-mu) @ white, dim=-1)
    paths_q = [paths["sketch"][i] for i in ids]
    queries = prev.extract(encoder, filters, paths_q, "sketch")
    queries["visual"] = F.normalize((queries["visual"]-mu) @ white, dim=-1)
    hist, errors = defaultdict(list), []
    k = 200 if split=="sketchy_2" else 100
    cutoff = 200 if split=="sketchy_2" else 0
    count = torch.bincount(gl)
    maxpos = int(count.max())
    for i in range(0, len(ids), 64):
        sl = slice(i, i+64)
        q = {k: item[sl] for k, item in queries.items() if k != "lexical"}
        visual = q["visual"] @ anchors["visual"].T
        text = q["point"] @ anchors["point"].T
        prior, z, out = model.tables(queries["lexical"][sl], anchors["lexical"], visual, text)
        scores = {k: encoder.scores(dict(**q, lexical=value.float()), g)
                  for k, value in zip(model.KEYS, out.unbind(1), strict=True)}
        # Only now use labels to split the already computed score changes.
        labels = ql[ids[sl]]
        origin = scores["original"]
        base = rank.positions(origin, labels, gl, cutoff, maxpos)
        overlaps = out @ g["lexical"].double().T
        change = (overlaps/overlaps[:, :1]).log()
        for j, key in enumerate(model.KEYS):
            current = rank.positions(scores[key], labels, gl, cutoff, maxpos)
            parts, ap = rank.split(base, current, count[labels], cutoff)
            metrics = data.metric(scores[key], labels, gl, split, canonical=True)
            extra = rank.evidence(origin, labels, gl, k, change[:, j])
            transitions = ((base[3]>0)!=(current[3]>0)).double()
            report = torch.stack((*parts, *extra, transitions, *ap), dim=1)
            assert report.shape[1] == len(rank.COLUMNS) and torch.isfinite(report).all()
            errors.append((ap[1]-metrics[:, 0]).abs().max().item())
            hist[key].append(report.numpy())
        if i%512==0:
            print("queries", i, max(errors), flush=True)
    assert max(errors)<1e-6
    assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
    arrays = dict(query_index=ids, class_id=ql[ids].numpy(), source_id=source.cpu().numpy())
    arrays.update({key:np.concatenate(parts) for key,parts in hist.items()})
    results = {key:arrays[key].mean(0).tolist() for key in model.KEYS}
    print("together", results["together"], flush=True)
    f = data.OUT/f"rank-{phase}-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, results=results, phase=phase, panel=len(ids),
        keys=list(results), error=max(errors), columns=rank.COLUMNS,
        npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    p.add_argument("--phase", choices=("pilot",), default="pilot")
    args = p.parse_args()
    run(args.split, args.commit, args.phase)
