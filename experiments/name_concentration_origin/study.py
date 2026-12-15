"""What makes a photo look concentrated? Scale, standardized top gap or remaining shape."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_photo_offset import study as prev
from tf_sbir import name_concentration_origin as model, name_selection_audit
from tf_sbir.single_noun import geometry

original, data, ar = prev.original, prev.data, prev.ar
local_agreement_retrieval = prev.local_agreement_retrieval
BRANCH = "research/name-concentration-origin"
PLAN = ("Diagnostic on frozen WG and native CLIP. Decompose root affinity to a uniform "
        "vocabulary and its win probability by exchanging centered logit standard deviation, "
        "top-two gap in tail units and normalized tail. Exact average over all six orders. "
        "Primary test: the standardized gap explains over half the increase in U source win "
        "rate from all opponents to the frozen head on both splits. Parallel domain question: "
        "does the same factor explain a majority of the native paired difference in root "
        "affinity and does the sign survive both common-prompt controls? Cross templates only "
        "as post-score diagnostics. No temperature search, retrieval change or new prompts.")


def sources():
    return {**prev.sources(), **original.common.sources(Path(__file__), Path(model.__file__), Path(name_selection_audit.__file__))}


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
    k = 100 if split=="sketchy_1" else 200
    scores = []
    for i in range(0, len(ids), 64):
        q = {k: item[i:i+64] for k, item in queries.items()}
        scores.append(encoder.scores(q, g))
    scores = torch.cat(scores)
    assert scores.isfinite().all()
    assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
    # No crossed prompt enters retrieval or opponent selection.
    draw, photo = encoder.nouns.draw, encoder.nouns.photo
    a, b = nq["native"][ids], ng["native"][source]
    qd, qp, gd, gp = [100*(x@words.T) for x, words in ((a, draw), (a, photo), (b, draw), (b, photo))]
    pq, yg = queries["lexical"].double().log(), g["lexical"].double().log()
    assert pq.isfinite().all() and yg.isfinite().all()
    groups = ((qd, gp), (qd, gd), (qp, gp), (qp, gd), (pq, yg[source]))
    pair, means = zip(*(model.study_pair(x, y) for x, y in groups), strict=True)
    effects = torch.stack(pair, 1).cpu().numpy()
    levels = torch.stack(means, 1).cpu().numpy()
    rows = torch.zeros(len(ids), len(model.GROUPS), 2, 4, dtype=torch.double)
    valid = torch.zeros(len(ids), dtype=torch.bool)
    for j in range(len(classes)):
        loc = torch.nonzero(ql[ids]==j).flatten()
        src = source[loc].cpu()
        assert (gl[src]==j).all()
        members = (gl==j)
        positions = members.long().cumsum(0)[src]-1
        values, ok = model.local(scores[loc][:, members], positions.cuda(), yg[members], k)
        rows[loc], valid[loc] = values.cpu(), ok.cpu()
        if j%5==0:
            print("class", j, flush=True)
    arrays = dict(query_index=ids, class_id=ql[ids].numpy(), source_id=source.cpu().numpy(),
                  valid=valid.numpy(), paired=effects, levels=levels, selected=rows.numpy())
    print("domain", effects.mean(0)[:, 0], "opponents", rows[valid].mean(0)[:, 1], flush=True)
    f = data.OUT/f"factors-{phase}-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, phase=phase, panel=len(ids),
        k=k, factors=model.FACTORS, metrics=model.METRICS, groups=model.GROUPS, pairs=model.PAIRS,
        common=int(valid.sum()), selected=rows[valid].mean(0).tolist(), paired=effects.mean(0).tolist(),
        levels=levels.mean(0).tolist(), npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    p.add_argument("--phase", choices=("full",), default="full")
    args = p.parse_args()
    run(args.split, args.commit, args.phase)
