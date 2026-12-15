"""Single-image source retrieval with per-word corroboration, assessed against the locked scores."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_photo_offset import study as prev
from tf_sbir import conditional_name_residual as model, residual_word_exchange
from tf_sbir.single_noun import geometry

original, data, ar = prev.original, prev.data, prev.ar
local_agreement_retrieval = prev.local_agreement_retrieval
BRANCH = "research/conditional-name-residual"
PLAN = ("Instance follow-up only. Keep WG. Conditional on each lexical match w, remove w, "
        "renormalize each remaining distribution and project both square roots away from "
        "the constant and two conditional prompt Gram directions. The only candidate is "
        "G times the sum of p_w y_w times one plus the residual dot product. Full Sketchy "
        "only if both pilot APs exceed 75, mean AP at least original, mean within-class "
        "source wins exceed original, centered, permuted axes and permuted context and "
        "source top-ten hits do not decrease on either split. Report the geometry-only "
        "control, missed classes, no conditioning, no projection and reversed effect. "
        "No alternative selected. No TU before a separate full-data decision and lock.")


def sources():
    return {**prev.sources(), **original.common.sources(Path(__file__), Path(model.__file__), Path(residual_word_exchange.__file__))}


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
    mismatch = model.codes(g["lexical"], frame, wrong, g["lexical"].roll(301, 1))
    hist, results = defaultdict(list), {}
    error = 0.
    for i in range(0, len(ids), 64):
        sl = slice(i, i+64)
        q = {k: item[sl] for k, item in queries.items()}
        base = encoder.scores(q, g)
        query = model.codes(q["lexical"], frame, wrong)
        scores = model.scores(query, photo, mismatch, base)
        kl = prev.reflected_retrieval.gaussian.divergence(q["inverse"], q["logdet"],
                                                         g["covariance"], g["logdet"])
        t = q["point"] @ g["point"].T
        v = q["visual"] @ g["visual"].T
        scores["geometry"] = ((v+t)/2)*(-kl).exp()
        peak = (base-(q["lexical"] @ g["lexical"].T)*scores["geometry"]).abs().max()
        error = max(error, float(peak))
        assert error<1e-6 and tuple(scores)==model.KEYS
        labels = ql[ids[sl]]
        for key, score in scores.items():
            assert score.dtype==torch.float32 and score.isfinite().all()
            ap = data.metric(score, labels, gl, split, canonical=i%4096==0)
            diag = original.pilot.origin.rows(score, source[sl], labels.cuda(), gl.cuda()).cpu()
            hist[key].append(torch.cat((ap, diag), 1))
        if i % 256 == 0:
            print("queries", i, flush=True)
    assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
    arrays = dict(query_index=ids, class_id=ql[ids].numpy(), source_id=source.cpu().numpy())
    for key, parts in hist.items():
        z = arrays[key] = torch.cat(parts).numpy()
        results[key] = dict(**original.summarize(z), win=float(z[:, 5].mean(dtype=float)))
        print(key, results[key], flush=True)
    f = data.OUT/f"conditional-{phase}-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, phase=phase, panel=len(ids), results=results,
        error=error, keys=model.KEYS, columns=("AP", "P", *original.pilot.origin.SINGLES),
        npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    p.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    args = p.parse_args()
    run(args.split, args.commit, args.phase)
