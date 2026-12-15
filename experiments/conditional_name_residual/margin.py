"""Which factor limits the residual's ability to change the source rank?"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_photo_offset import study as prev
from tf_sbir import conditional_name_residual as model, residual_word_exchange
from tf_sbir import conditional_name_margin as margin
from tf_sbir.single_noun import geometry
from experiments.conditional_name_residual import study

original, data, ar = prev.original, prev.data, prev.ar
local_agreement_retrieval = prev.local_agreement_retrieval
BRANCH = "research/conditional-name-residual"
PLAN = ("Audit only, never use this to change the specified transfer rule. Use all within-class "
        "source decisions, and separately weight by source frequency or retain only top K same-class "
        "opponents fixed by WG. We expect a much greater win gain for context alone versus the "
        "uninformative constant than after WG. Test whether the majority of favorable corrections "
        "and adverse changes are suppressed by the prior margin. Split change in marginal value "
        "between W and G by averaging both orders. Do not declare one dominant factor unless it "
        "accounts for more than half in both splits. No parameter search.")


def sources():
    return {**prev.sources(), **original.common.sources(Path(__file__), Path(model.__file__), Path(residual_word_exchange.__file__), Path(study.__file__), Path(margin.__file__))}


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
    pieces, maximum = [], []
    k = 100 if split=="sketchy_1" else 200
    for i in range(0, len(ids), 64):
        sl = slice(i, i+64)
        q = {k: item[sl] for k, item in queries.items()}
        base = encoder.scores(q, g)
        query = model.codes(q["lexical"], frame, wrong)
        mass = query.mass@photo.mass.T
        context = model.agreements(query, photo)[2]/mass.clamp_min(torch.finfo(torch.double).tiny)
        assert context.abs().max()<=1+1e-8
        changed = (base*(1+context)).float()
        kl = prev.reflected_retrieval.gaussian.divergence(q["inverse"], q["logdet"],
                                                         g["covariance"], g["logdet"])
        t = q["point"] @ g["point"].T
        v = q["visual"] @ g["visual"].T
        geometry_only = ((v+t)/2)*(-kl).exp()
        word = q["lexical"] @ g["lexical"].T
        whole = query.root @ photo.root.T
        assert (word*geometry_only-base).abs().max()<1e-6
        # Only now expose these scores to the labels and source identities.
        labels = ql[ids[sl]]
        measures, error = margin.audit(base, context, changed, whole, word, geometry_only,
                                        source[sl].cuda(), torch.bincount(source, minlength=len(gl)).cuda(),
                                        labels.cuda(), gl.cuda(), k)
        pieces.append(measures.cpu())
        maximum.append(float(error))
        if i % 2048 == 0:
            print("queries", i, flush=True)
    assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
    rows = torch.cat(pieces).numpy()
    arrays = dict(query_index=ids, class_id=ql[ids].numpy(), source_id=source.cpu().numpy(), margins=rows)
    results = {}
    for name, part in zip(margin.STRATA, rows.transpose(1, 0, 2), strict=True):
        z = {"pairs": int(part[:, 0].sum()), "mean": part[:, 1:].mean(0).tolist()}
        results[name] = z
        print(name, z, flush=True)
    f = data.OUT/f"margin-{phase}-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, phase=phase, panel=len(ids), results=results,
        error=max(maximum), k=k, strata=margin.STRATA, fields=margin.FIELDS,
        npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    p.add_argument("--phase", choices=("full",), default="full")
    args = p.parse_args()
    run(args.split, args.commit, args.phase)
