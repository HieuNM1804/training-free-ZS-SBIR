"""Track which gallery items become popular across distinct source drawings."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_photo_offset import study as prev
from tf_sbir import photo_preference_depth as model
from tf_sbir.single_noun import geometry

original, data, ar = prev.original, prev.data, prev.ar
local_agreement_retrieval = prev.local_agreement_retrieval
BRANCH = "research/photo-preference-depth"
PLAN = ("Full Sketchy diagnostic. Within each class compare top 10 across drawings "
        "of different source rows. Subtract expected random overlap and normalize by its "
        "remaining range. H1: locked shares more photos with word than geometry or native. "
        "H2: locked selects low-A photos and more than half of this shift at the final "
        "native readout appears after mlp10. H3: late shared choices in native CLIP are "
        "also present in locked, requiring positive cross-drawing agreement and more than "
        "half of the native-to-locked excess appearing after mlp10. Check both splits. "
        "For the 25 native readouts also fix each side in turn. Compare same-query "
        "and other-source preferences. No score change, layer selection or transfer.")


def sources():
    return {**prev.sources(), **original.common.sources(Path(__file__), Path(model.__file__))}


@torch.inference_mode()
def run(split, commit):
    data.setup()
    nq, ng, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
    ids = np.arange(len(ql))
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

    def extract(rows, role):
        parts = defaultdict(list)
        for i, pixels in enumerate(ar.earlier.batches(rows)):
            x = model.trace(encoder, pixels, role, filters, original.model.read)
            for key, field in x.items():
                parts[key].append(field)
            if i%96==0:
                print("read", role, i, flush=True)
        out = {key: torch.cat(group) for key, group in parts.items()}
        out["visual"] = F.normalize((out["visual"]-mu)@white, dim=-1)
        return out

    g = extract(paths["photo"], "photo")
    q = extract(paths["sketch"], "sketch")
    replay = max(float((x["trace"][:, -1]-ref["native"]).abs().max())
                 for x, ref in ((q, nq), (g, ng)))
    assert replay<1e-4 and not any(p.requires_grad or p.grad is not None
                                   for p in encoder.reader.visual.parameters())
    all_tables = [defaultdict(list) for _ in model.SELECTORS]
    hist = []
    for i in range(0, len(ids), 64):
        sl = slice(i, i+64)
        x = {k: v[sl] for k, v in q.items()}
        native = x["trace"][:, -1].contiguous()@g["trace"][:, -1].contiguous().T
        word = x["lexical"]@g["lexical"].T
        kl = prev.reflected_retrieval.gaussian.divergence(x["inverse"], x["logdet"],
                                                         g["covariance"], g["logdet"])
        geom = ((x["point"]@g["point"].T+x["visual"]@g["visual"].T)/2)*(-kl).exp()
        score = encoder.scores(x, g)
        assert torch.equal(score, word*geom)
        labels = ql[sl]
        ap = data.metric(score, labels, gl, split, canonical=i%4096==0)
        diag = original.pilot.origin.rows(score, source[sl], labels.cuda(), gl.cuda()).cpu()
        hist.append(torch.cat((ap, diag), 1))
        for c in labels.unique().tolist():
            r, t = torch.where(labels==c)[0].cuda(), torch.where(gl==c)[0].cuda()
            for target, table in zip(all_tables, (native, word, geom, score), strict=True):
                target[c].append(table[r[:, None], t[None]])
        if i%2048==0:
            print("scored", i, flush=True)

    k, grouped = 10, defaultdict(list)
    for c in range(len(classes)):
        loc = torch.where(ql==c)[0]
        source_global = source[loc].cpu()
        assert (gl[source_global]==c).all()
        local = (gl==c).long().cumsum(0)[source_global]-1
        ix = torch.where(gl==c)[0].cuda()
        u, v = q["trace"][loc], g["trace"][ix]
        tables = [torch.cat(t[c]) for t in all_tables]
        profiles = model.levels(v, encoder.nouns.photo)
        trace, fixed, exposure, pairs = model.audit(tables, u, v, profiles, local.cuda(), k)
        lexical_A = g["lexical"][ix].double().sqrt().sum(1)/601**.5
        shift = torch.stack([(model.weights(t, k)@lexical_A).mean()/k-lexical_A.mean() for t in tables])
        photo = profiles.mean(0)
        drawing = model.levels(u, encoder.nouns.draw).mean(0)
        same = model.levels(u, encoder.nouns.photo).mean(0)
        paired = profiles[local].mean(0)
        for key, value in dict(history=trace, fixed=fixed, exposure=exposure, pairs=pairs,
                               reflected=shift, photo=photo, drawing=drawing, same=same,
                               paired=paired).items():
            grouped[key].append(value.cpu())
        print("audit", c, int(pairs), flush=True)

    z = torch.cat(hist).numpy()
    arrays = dict(query_index=ids, class_id=ql.numpy(), source_id=source.cpu().numpy(),
                  original=z, photos=torch.bincount(gl).numpy(),
                  **{k: torch.stack(v).numpy() for k, v in grouped.items()})
    f = data.OUT/f"depth-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, replay=replay, original=original.summarize(z),
        k=k, paths=model.PATHS, stages=model.STAGES, selectors=model.SELECTORS,
        metrics=model.METRICS, profiles=model.PROFILES, npz_sha256=data.encode.sha(f)))
    print("complete", split, original.summarize(z), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
