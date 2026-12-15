"""Does the increased lexical concentration gap actually contribute to ranking?"""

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
PLAN = ("Diagnostic on the two locked pilot panels and full galleries. For every sketch "
        "swap four factors between native and existing locked lexical probabilities only. "
        "The photo, text vector, visual vector and covariance are fixed. Exact 24-order "
        "decomposition of lexical concentration, category AP, source wins and misses. "
        "Predict changing spread increases A, amplifying the paired discrepancy, yet has "
        "positive Shapley AP and source win effects on both splits. Test whether spread "
        "alone accounts for more than half the AP gain if any. Control with unchanged "
        "order and the two endpoints. No intermediate arm selected or tuned.")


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
    hist, levels, tie = defaultdict(list), [], []
    for i in range(0, len(ids), 64):
        sl = slice(i, i+64)
        q = {k:item[sl] for k,item in queries.items()}
        raw = 100*(nq["native"][ids[sl]]@encoder.nouns.draw.T)
        terms = model.hybrids(raw, q["lexical"])
        terms[-1] = q["lexical"]
        terms[0] = raw.softmax(1)
        levels.append((terms.double().sqrt().sum(2)/601**.5).T.cpu())
        tie.append(torch.stack([(x.sort(1).values.diff(dim=1)==0).sum(1)
                                for x in (raw, q["lexical"])], 1).cpu())
        scores = {key:encoder.scores(dict(q, lexical=p), g)
                  for key,p in zip(model.KEYS, terms.unbind(0), strict=True)}
        labels = ql[ids[sl]]
        for key, score in scores.items():
            ap = data.metric(score, labels, gl, split, canonical=i==0)
            diag = original.pilot.origin.rows(score, source[sl], labels.cuda(), gl.cuda()).cpu()
            hist[key].append(torch.cat((ap, diag), 1))
        if i%256==0:
            print("queries", i, flush=True)
    assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
    arrays = dict(query_index=ids, class_id=ql[ids].numpy(), source_id=source.cpu().numpy(),
                  concentration=torch.cat(levels).numpy(), ties=torch.cat(tie).numpy())
    results = {}
    for key, parts in hist.items():
        z = arrays[key] = torch.cat(parts).numpy()
        results[key] = dict(**original.summarize(z), win=float(z[:, 5].mean(dtype=float)))
    print("endpoints", results["arm00"], results["arm15"], flush=True)
    f = data.OUT/f"intervene-{phase}-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, phase=phase, panel=len(ids),
        results=results, factors=model.FACTORS, keys=model.KEYS,
        columns=("AP", "P", *original.pilot.origin.SINGLES), npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    p.add_argument("--phase", choices=("pilot",), default="pilot")
    args = p.parse_args()
    run(args.split, args.commit, args.phase)
