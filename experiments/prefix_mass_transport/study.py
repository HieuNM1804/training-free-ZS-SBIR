"""Apply each photo's actual patch-driven change in uncertainty to a common reference."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_photo_offset import study as prev
from experiments.photo_preference_depth import paths as audit
from tf_sbir import prefix_mass_transport as model, reference_rank_spectrum as reference
from tf_sbir.text_visual_fusion import TextQuery
from tf_sbir.single_noun import geometry

original, data, ar = prev.original, prev.data, prev.ar
local_agreement_retrieval = prev.local_agreement_retrieval
BRANCH = "research/prefix-mass-transport"
PLAN = ("Primary: monotone prefix size transport from shared pre-message confidence "
        "through this photo's 00 to 11 coupling, keeping final ranks fixed. Independent "
        "coupling gives the original, reverse coupling preserves both marginals, rank "
        "transport omits the uniform prefix representation. Compare fixed final means "
        "and repeat on native B1 as controls. Full only if both locked pilot APs above "
        "75, equal-split mean AP and source wins improve over own, reverse and ordinary "
        "rank, no loss in total source hits vs own, and mean AP beats fixed profile. "
        "No alternative selected. No tuning or TU.")


def sources():
    return {**audit.sources(), **original.common.sources(Path(__file__), Path(model.__file__), Path(reference.__file__))}


@torch.inference_mode()
def run(split, commit, phase):
    data.setup()
    nq, ng, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
    ids = original.probe.pilot(paths["sketch"]) if phase=="pilot" else np.arange(len(ql))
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

    def photos(rows):
        x = defaultdict(list)
        for i, pixels in enumerate(ar.earlier.batches(rows)):
            values = audit.traced(encoder, pixels, filters)
            x["before"].append(values["native"][:, 0].contiguous())
            x["final"].append(values["native"][:, -1].contiguous())
            for k in ("visual", "lexical", "point", "logdet", "covariance"):
                x[k].append(values[k])
            if i%96==0:
                print("photo", i, flush=True)
        return {k: torch.cat(v) for k, v in x.items()}

    anchors = photos(refs)
    mu, white, _ = geometry(anchors["visual"].cpu())
    g = photos(paths["photo"])
    q = prev.extract(encoder, filters, [paths["sketch"][i] for i in ids], "sketch")
    for x in (g, q):
        x["visual"] = F.normalize((x["visual"]-mu)@white, dim=-1)
    assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
    raw_q, raw_g = nq["native"][ids], ng["native"]
    words = data.word_banks()
    draw = (100*(raw_q@words["source"].T)).log_softmax(-1).exp()
    photo = (100*(raw_g@words["target"].T)).log_softmax(-1).exp()
    error = float((photo-g["final"]).abs().max())
    assert error<1e-4, error
    text = data.base.historical()(TextQuery(data.ROOT/"baselines/text601_k8_sum/constants.pt"), raw_q, 601, 30)
    banks = dict(native=model.conditions(photo, g["before"], anchors["final"], anchors["before"]),
                 locked=model.conditions(g["lexical"], g["before"], anchors["lexical"], anchors["before"]))
    hist, results, profiles, transport = defaultdict(list), {}, {}, {}
    a = model.encode(model.descending(g["before"]))
    prior = model.encode(model.descending(anchors["before"]).mean(0))
    lost = ((a<=0)*prior).sum(1)
    for name, table in banks.items():
        b = model.encode(model.descending(table["own"]))
        same = model.carry(a, b, a)
        out = model.carry(a, b, prior)
        applied = model.assign(table["own"], model.decode(out).float())
        assert torch.equal(applied, table["prefix"])
        assert (same-b).abs().max()<1e-10
        ref = F.normalize(prior*(a>0), p=1, dim=1)
        before = (ref-a).abs().sum(1)/2
        after = (out-b).abs().sum(1)/2
        assert (after-before).max()<1e-9
        transport[name] = dict(replay=float((same-b).abs().max()), before=float(before.mean()),
                               after=float(after.mean()), lost=float(lost.mean()), peak=float(lost.max()),
                               rows=int((lost>0).sum()))
    for arm, fields in banks.items():
        for key, v in fields.items():
            assert (v.sum(1)-1).abs().max()<1e-5
            rank = fields["own"].argsort(dim=1, descending=True, stable=True)
            sorted_p = v.gather(1, rank)
            assert (sorted_p[:, :-1]>=sorted_p[:, 1:]).all()
            if key.startswith("reference"):
                assert torch.equal(sorted_p, sorted_p[0:1].expand_as(v))
            a = v.double().sqrt().sum(1)/601**.5
            profiles[arm+"_"+key] = [float(v.max(1).values.double().mean()), float(a.mean()), float(a.std())]

    for i in range(0, len(ids), 64):
        sl = slice(i, i+64)
        kl = prev.reflected_retrieval.gaussian.divergence(q["inverse"][sl], q["logdet"][sl],
                                                         g["covariance"], g["logdet"])
        t = q["point"][sl]@g["point"].T
        v = q["visual"][sl]@g["visual"].T
        geom = ((t+v)/2)*(-kl).exp()
        for arm, base, p in (("native", text[sl]@raw_g.T, draw[sl]),
                             ("locked", geom, q["lexical"][sl])):
            scores = {"base":base, **{k: (p@y.T)*base for k, y in banks[arm].items()}}
            labels = ql[ids[sl]]
            for key, score in scores.items():
                assert torch.isfinite(score).all()
                ap = data.metric(score, labels, gl, split, canonical=i%4096==0)
                diag = original.pilot.origin.rows(score, source[sl], labels.cuda(), gl.cuda()).cpu()
                hist[arm+"_"+key].append(torch.cat((ap, diag), 1))
        if i%512==0:
            print("queries", i, flush=True)
    arrays = dict(query_index=ids, class_id=ql[ids].numpy(), source_id=source.cpu().numpy())
    for key in model.KEYS:
        z = arrays[key] = torch.cat(hist[key]).numpy()
        results[key] = dict(**original.summarize(z), win=float(z[:, 5].mean(dtype=float)))
        print(key, results[key], flush=True)
    f = data.OUT/f"prefix-{phase}-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, error=error, results=results, keys=model.KEYS,
        phase=phase, panel=len(ids), profiles=profiles, transport=transport, columns=("AP", "P", *original.pilot.origin.SINGLES),
        npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    p.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    args = p.parse_args()
    run(args.split, args.commit, args.phase)
