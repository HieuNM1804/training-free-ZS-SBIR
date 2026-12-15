"""Do other names provide incremental evidence in the strongest locked-score pairs?"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_photo_offset import study as prev
from tf_sbir import residual_word_evidence as model
from tf_sbir.single_noun import geometry

original, data, ar = prev.original, prev.data, prev.ar
local_agreement_retrieval = prev.local_agreement_retrieval
BRANCH = "research/residual-word-evidence"
PLAN = ("Diagnostic only. No update to scoring. On both fixed pilots require positive "
        "mean residual Bhattacharyya contrast and positive contrast beyond expected "
        "permutation, matching on the locked score within query and dominant word. "
        "Check both signs also within posterior log odds and photo log odds separately. "
        "Bracket positive rows by the nearest negatives on both sides, never extrapolate, "
        "average rows then queries. Require at least half of queries supported in each "
        "of those three comparisons on each split to pursue a class-ranking intervention. "
        "Audit the source photo separately against its class, unrestricted and within "
        "dominant word. Do not interpret head separation alone as incremental evidence.")


def sources():
    return {**prev.sources(), **original.common.sources(Path(__file__), Path(model.__file__))}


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
    hist, pieces = [], []
    k = 100 if split == "sketchy_1" else 200
    for i in range(0, len(ids), 32):
        sl = slice(i, i+32)
        q = {k: item[sl] for k, item in queries.items()}
        score = encoder.scores(q, g)
        labels = ql[ids[sl]]
        ap = data.metric(score, labels, gl, split, canonical=True)
        diag = original.pilot.origin.rows(score, source[sl], labels.cuda(), gl.cuda()).cpu()
        hist.append(torch.cat((ap, diag), 1))
        measures = model.audit(score, q["lexical"], g["lexical"], labels.cuda(),
                               gl.cuda(), source[sl].cuda(), k)
        pieces.append(measures.cpu())
        if i % 256 == 0:
            print("queries", i, flush=True)
    assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
    z, audit = torch.cat(hist).numpy(), torch.cat(pieces).numpy()
    arrays = dict(query_index=ids, class_id=ql[ids].numpy(), source_id=source.cpu().numpy(),
                  original=z, audit=audit)
    results = {}
    for tag, group in zip(model.STRATA, audit.transpose(1, 0, 2), strict=True):
        use = group[:, 0]>0
        results[tag] = dict(queries=int(use.sum()), pairs=int(group[:, 0].sum()),
                            averages=group[use, 1:].mean(0).tolist())
        print(tag, results[tag], flush=True)
    f = data.OUT/f"diagnose-{phase}-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, results=results, phase=phase, panel=len(ids),
        original=original.summarize(z), k=k, strata=model.STRATA, columns=("count", "span", *model.FIELDS),
        npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    p.add_argument("--phase", choices=("pilot",), default="pilot")
    args = p.parse_args()
    run(args.split, args.commit, args.phase)
