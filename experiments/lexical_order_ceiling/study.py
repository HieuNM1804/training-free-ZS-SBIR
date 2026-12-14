"""Does the unnamed part of word agreement attract typical photos of the right category?"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_photo_offset import study as earlier
from tf_sbir import lexical_order_ceiling as model
from tf_sbir.single_noun import geometry
from tf_sbir.text_visual_fusion import TextQuery

original, data = earlier.original, earlier.data
local_agreement_retrieval, extract = earlier.local_agreement_retrieval, earlier.extract
BRANCH = "research/lexical-order-ceiling"
PLAN = ("Full Sketchy diagnostic only. Is the within-class drop from W due to an upper bound "
        "independent of word identity? Factor W into sorted dot times recos and contrast with "
        "ordinary cosine times the product of norms. Hold both the native B1 and the locked "
        "geometry fixed in separate arms. No transfer or selection among controls.")


def sources():
    return {**earlier.sources(), **original.common.sources(Path(__file__), Path(model.__file__))}


@torch.inference_mode()
def run(split, commit):
    data.setup()
    base_q, base_g, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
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
    anchors = extract(encoder, filters, refs, "photo")
    mu, white, _ = geometry(anchors["visual"].cpu())
    q = extract(encoder, filters, [paths["sketch"][i] for i in ids], "sketch")
    g = extract(encoder, filters, paths["photo"], "photo")
    assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
    for x in (anchors, q, g):
        x["visual"] = F.normalize((x["visual"]-mu) @ white, dim=-1)
        assert torch.isfinite(x["visual"]).all() and torch.isfinite(x["lexical"]).all()
    raw_q, raw_g = base_q["native"], base_g["native"]
    words = data.word_banks()
    a = (100*(raw_q @ words["source"].T)).log_softmax(-1).exp()
    b = (100*(raw_g @ words["target"].T)).log_softmax(-1).exp()
    hist, results, errors = defaultdict(list), {}, []
    text = data.base.historical()(TextQuery(data.ROOT/"baselines/text601_k8_sum/constants.pt"), raw_q, 601, 30)
    for i in range(0, len(ids), 64):
        sl = slice(i, i+64)
        kl = earlier.reflected_retrieval.gaussian.divergence(q["inverse"][sl], q["logdet"][sl],
                                                            g["covariance"], g["logdet"])
        t = q["point"][sl] @ g["point"].T
        v = q["visual"][sl] @ g["visual"].T
        geom = ((t+v)/2)*(-kl).exp()
        native = text[sl] @ raw_g.T
        for arm, base, query, photo in (("native", native, a[sl], b),
                                         ("locked", geom, q["lexical"][sl], g["lexical"])):
            scores, error = model.factors(base, query, photo)
            errors.append(error)
            for name, score in scores.items():
                assert torch.isfinite(score).all()
                ap = data.metric(score, ql[sl], gl, split, canonical=i%4096 == 0)
                diag = original.pilot.origin.rows(score, source[sl], ql[sl].cuda(), gl.cuda()).cpu()
                hist[arm+"_"+name].append(torch.cat((ap, diag), 1))
        if i%1024 == 0:
            print("queries", i, flush=True)
    arrays = dict(query_index=ids, class_id=ql.numpy(), source_id=source.cpu().numpy())
    for key, pieces in hist.items():
        z = arrays[key] = torch.cat(pieces).numpy()
        results[key] = dict(**original.summarize(z), win=float(z[:, 5].mean(dtype=float)))
        print(key, results[key], flush=True)
    peak = torch.stack(errors).amax(0)
    assert peak.max() < 1e-5
    f = data.OUT/f"cap-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, results=results, error=peak.tolist(),
        columns=("AP", "P", *original.pilot.origin.SINGLES), npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
