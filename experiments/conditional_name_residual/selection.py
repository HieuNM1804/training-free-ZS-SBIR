"""Can strong-opponent reversals be explained by photo preferences shared across drawings?"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_photo_offset import study as prev
from tf_sbir import conditional_name_residual as model, residual_word_exchange
from tf_sbir import name_selection_audit as selection
from tf_sbir.single_noun import geometry
from experiments.conditional_name_residual import study

original, data, ar = prev.original, prev.data, prev.ar
local_agreement_retrieval = prev.local_agreement_retrieval
BRANCH = "research/conditional-name-residual"
PLAN = ("No score change. Freeze source comparisons before other sketches enter the audit. "
        "Average top-K membership over drawings of other sources in class, redraws of this "
        "source and this drawing alone. Use exactly the same source-excluded opponents "
        "universe and fractional ties. Restrict contrasts to matched support. Primary "
        "quantity is outside minus whole win rate. Hypothesis: other-source drawings already "
        "account for more than half the total drop on both splits. Check whether subtracting "
        "the uniform component of whole makes the hard-opponent gap nonnegative. "
        "Source IDs, class and donors are evaluation information only.")


def sources():
    return {**prev.sources(), **original.common.sources(Path(__file__), Path(model.__file__), Path(residual_word_exchange.__file__), Path(study.__file__), Path(selection.__file__))}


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
    frame = model.planes(encoder.nouns.draw, encoder.nouns.photo)
    wrong = model.shuffled_frame(frame)
    photo = model.codes(g["lexical"], frame, wrong)
    k = 100 if split=="sketchy_1" else 200
    # All inference is independent. No class, source or other query contributes to any score.
    all_tables = [[] for _ in selection.METHODS]
    for i in range(0, len(ids), 64):
        sl = slice(i, i+64)
        q = {k: item[sl] for k, item in queries.items()}
        base = encoder.scores(q, g)
        query = model.codes(q["lexical"], frame, wrong)
        mass = (query.mass@photo.mass.T).clamp_min(torch.finfo(torch.double).tiny)
        c, cn, e, _ = model.agreements(query, photo)
        h = query.root@photo.root.T
        uniform = query.root.sum(1, keepdim=True)*photo.root.sum(1)/query.root.shape[1]
        tables = (base, h, uniform, h-uniform, c/mass, cn/mass, e/mass)
        # Retain within-class entries only after every arm scored the full gallery.
        for label in torch.unique(ql[ids[sl]]):
            rows = torch.nonzero(ql[ids[sl]]==label).flatten()
            cols = torch.nonzero(gl==label).flatten()
            for store, score in zip(all_tables, tables, strict=True):
                store.append((int(label), score[rows[:, None], cols[None]].clone()))
        if i % 2048 == 0:
            print("queries", i, flush=True)
    assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
    # Only the audit below relates decisions made by different queries.
    counts = torch.zeros(len(ids), 2, dtype=torch.long)
    outcomes = torch.zeros(len(ids), len(selection.GROUPS), len(selection.METHODS), dtype=torch.double)
    for label in range(len(classes)):
        loc = torch.nonzero(ql[ids]==label).flatten()
        subset = [torch.cat([x for c, x in parts if c==label]) for parts in all_tables]
        src = source[loc].cpu()
        assert (gl[src]==label).all()
        local = (gl==label).long().cumsum(0)[src]-1
        n, x = selection.evaluate(subset[0], subset, local.cuda(), k)
        counts[loc], outcomes[loc] = n.cpu(), x.cpu()
    valid = (counts>0).all(1)
    means = outcomes[valid].mean(0).tolist()
    arrays = dict(query_index=ids, class_id=ql[ids].numpy(), source_id=source.cpu().numpy(),
                  counts=counts.numpy(), outcomes=outcomes.numpy())
    print("common support", int(valid.sum()), means, flush=True)
    f = data.OUT/f"selection-{phase}-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, phase=phase, panel=len(ids), results=means,
        common=int(valid.sum()), k=k, groups=selection.GROUPS, methods=selection.METHODS,
        npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    p.add_argument("--phase", choices=("full",), default="full")
    args = p.parse_args()
    run(args.split, args.commit, args.phase)
