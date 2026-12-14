"""A large relative gain on mismatches motivates changing which population gets structural credit."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.structure_conditioned_agreement import study
from tf_sbir import conditional_agreement_posterior as posterior
from tf_sbir.single_noun import geometry

prev, data, original, model = study.prev, study.data, study.original, study.model
BRANCH, encode = study.BRANCH, study.encode
local_agreement_retrieval, patch_relation_retrieval = study.local_agreement_retrieval, study.patch_relation_retrieval
PLAN = ("Use the fraction of structural energy explained as the structural share of word agreements. "
        "Expect the large prior boost for mismatches to drop while preserving source improvement. "
        "Compare unchanged, earlier prior mixture, reverse, same-depth and Gaussian baselines. "
        "Advance the posterior rule to both full splits if both pilot APs reach 75, the average "
        "AP is above the Gaussian product, and mean source top ten strictly exceeds both original "
        "and reverse. No tuning. Transfer requires >75 and >=5 points above B1 per split, "
        "higher mean AP than the lock and higher source hits on both splits.")


def sources():
    return {**study.sources(), **original.common.sources(Path(__file__), Path(posterior.__file__))}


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
    relations = patch_relation_retrieval.PatchRelations(device='cuda')
    anchors = prev.extract(encoder, filters, refs, "photo")
    mu, white, _ = geometry(anchors["visual"].cpu())
    q = encode(encoder, filters, [paths["sketch"][i] for i in ids], "sketch", relations)
    g = encode(encoder, filters, paths["photo"], "photo", relations)
    assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
    for x in (anchors, q, g):
        x["visual"] = F.normalize((x["visual"]-mu) @ white, dim=-1)
        assert torch.isfinite(x["visual"]).all() and torch.isfinite(x["lexical"]).all()
    hist, results, errors, fractions = defaultdict(list), {}, [], []
    for i in range(0, len(ids), 64):
        sl = slice(i, i+64)
        one = {k: v[sl] for k, v in q.items()}
        kl = prev.reflected_retrieval.gaussian.divergence(one["inverse"], one["logdet"],
                                                           g["covariance"], g["logdet"])
        t = one["point"] @ g["point"].T
        v = one["visual"] @ g["visual"].T
        geom = ((t+v)/2)*(-kl).exp()
        p, r = one["lexical"], g["lexical"]
        independent, maximum = p @ r.T, model.maximal(p, r)
        cosine = one["early"] @ g["deep"].T
        prob = model.explained(one["early"], g["deep"])
        reverse = model.explained(one["deep"], g["early"])
        symmetric = model.explained(one["deep"], g["deep"])
        prior = model.conditional(independent, maximum, prob)
        joint = posterior.weighted(independent, maximum, prob)
        # Measure the structural share among accepted draws under both models.
        prior_share = prob*maximum/prior.clamp_min(1e-35)
        induced = torch.where(maximum > 0, prob*(joint/maximum.clamp_min(1e-35)), 0.)
        check = model.conditional(independent, maximum, induced)
        base = independent*geom
        errors.append(torch.stack(((independent-joint).clamp_min(0).max(),
                                   (joint-prior).clamp_min(0).max(), (prior-maximum).clamp_min(0).max(),
                                   (joint-check).abs().max(), (base-encoder.scores(one, g)).abs().max())))
        scores = dict(original=base, paired=prior*geom, posterior=joint*geom,
                      reversed=posterior.weighted(independent, maximum, reverse)*geom,
                      symmetric=posterior.weighted(independent, maximum, symmetric)*geom,
                      gaussian=base*(cosine-1).exp())
        for key, score in scores.items():
            assert torch.isfinite(score).all()
            ap = data.metric(score, ql[ids[sl]], gl, split, canonical=i%4096 == 0)
            diag = original.pilot.origin.rows(score, source[sl], ql[ids[sl]].cuda(), gl.cuda()).cpu()
            hist[key].append(torch.cat((ap, diag), 1))
        # Summaries after scoring only. Do not use class IDs or partner scores in the rule.
        fractions.append(torch.stack([original.pilot.origin.rows(z, source[sl], ql[ids[sl]].cuda(), gl.cuda())[:, :3]
                                      for z in (prob, prior_share, induced, independent, prior, joint)], 1).cpu())
        if i % 512 == 0:
            print("queries", i, flush=True)
    arrays = dict(query_index=ids, class_id=ql[ids].numpy(), source_id=source.cpu().numpy(),
                  measurements=torch.cat(fractions).numpy())
    for key, pieces in hist.items():
        assert key not in arrays
        z = arrays[key] = torch.cat(pieces).numpy()
        results[key] = dict(**original.summarize(z), win=float(z[:, 5].mean(dtype=float)))
        print(key, results[key], flush=True)
    peak = torch.stack(errors).amax(0)
    assert peak.max() < 1e-5
    f = data.OUT/f"post-{phase}-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, results=results, error=peak.tolist(), phase=phase,
        panel=len(ids), stats=("explained", "prior_share", "induced", "independent", "prior", "joint"),
        columns=("AP", "P", *original.pilot.origin.SINGLES), npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    p.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    args = p.parse_args()
    run(args.split, args.commit, args.phase)
