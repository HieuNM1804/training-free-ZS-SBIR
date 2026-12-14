"""Does replacing direct MLP terms help because it changes a common photo preference?"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.paired_domain_geometry import intervene, study
from tf_sbir import centered_mlp_response


data = study.data


def sources():
    return {**intervene.sources(), **study.capture.common.sources(Path(__file__))}


def pilot(paths):
    import hashlib
    from collections import defaultdict

    groups = defaultdict(list)
    for i, path in enumerate(paths):
        groups[path.split("/")[2]].append(i)
    return np.sort([i for ids in groups.values() for i in sorted(ids, key=lambda j: hashlib.sha256(
        ("latent-42/"+paths[j]).encode()).digest())[:32]])


def probes(query, g, raw, seen, null):
    direct = F.normalize(raw)
    v = direct - g
    seen_mean = seen.mean(0)
    # Diagnostic averages are only computed after the original and intervened
    # images are encoded. They never enter an eligible retrieval candidate.
    avg = query.mean(0)
    center = v @ avg
    b = v @ seen_mean
    total = (query.double().T @ query.double()) / len(query)
    var = (v.double() * (v.double() @ total)).sum()
    fraction = float(center.double().square().sum()/var)
    projected = float(1 - (center-b).double().square().sum()/center.double().square().sum())
    base = query @ g.T
    new = query @ direct.T
    # Displacements are of the original normalized points.
    num = query @ raw.T
    radial_only = base / raw.norm(dim=1)
    extremes = float(torch.maximum(num.abs().max(), radial_only.abs().max()))
    # Only controls use a fixed positive scale if their values are not cosines.
    common = base + center[None]
    remaining = new - center[None]
    assert torch.allclose(common+remaining, base+new, atol=3e-6, rtol=0)
    assert max(float(common.abs().max()), float(remaining.abs().max()), extremes) < 4
    return {"base": base, "photo_mlp": new, "matched_angle": query @ null.T,
            "probe_seen": (base+b[None])/4, "mean_only": common/4, "residual_only": remaining/4,
            "numerator": num/4, "denominator": radial_only/4}, fraction, projected


@torch.inference_mode()
def run(split, commit):
    x, u, mem, ql, gl, src, cls, coverage, meta, error = intervene.setup(split)
    q, g, _, _, paths, _, _ = data.evaluate.load_split(study.CACHE, split)
    idx = pilot(paths["sketch"])
    n = len(ql)
    mlp = x[n:, 2:25:2].sum(1)
    mean = mem["parts"][:, 2:25:2].double().mean(0).sum(0).float().cuda()
    raw = u[n:] - mlp + mean
    null = centered_mlp_response.move(u[n:], F.normalize(raw), (mean-mlp).roll(137, 1))
    assert ((null*u[n:]).sum(1)-(F.normalize(raw)*u[n:]).sum(1)).abs().max() < 1e-5
    ref, _ = study.capture.capture.reference()
    memory = study.NounMatch(data.ROOT / "baselines/text601_k8_sum", ref)
    variants = {"visual": u[:n], "b1": data.base.historical()(memory.b1, q["native"], 601, 30.)}
    arrays = dict(query_index=idx, class_id=ql.numpy()[idx])
    reports = {}
    for name, query in variants.items():
        mats, fraction, projection = probes(query[idx], u[n:], raw, ref["native"].cuda(), null)
        print(name, "mean fraction", fraction, "seen explains mean", projection, flush=True)
        scores = {}
        for key, score in mats.items():
            assert score.abs().max() <= 1 + 1e-6
            metrics = []
            for i in range(0, len(idx), 64):
                sl = slice(i, i+64)
                metrics.append(data.metric(score[sl], ql[idx[sl]], gl, split, canonical=True))
            vals = torch.cat(metrics)
            arrays[name+"_"+key] = vals.numpy()
            scores[key] = (vals.double().mean(0)*100).tolist()
            print(name, key, scores[key], flush=True)
        reports[name] = dict(mean_fraction=fraction, probe_r2=projection, metrics=scores)
        del mats
    path = data.OUT / f"probe-{split}.npz"
    np.savez_compressed(path, **arrays)
    data.encode.write_json(path.with_suffix(".json"), dict(split=split, classes=cls, coverage=coverage,
        reference=data.encode.sha(data.OUT / "reference.json"), results=reports, sources=sources(),
        queries=len(idx), photos=len(gl), replay=error, device=torch.cuda.get_device_name(), bank=meta["bank"],
        exploratory_only=["mean_only", "residual_only"], cosine=["base", "photo_mlp", "matched_angle"],
        fixed_rescaling_other_controls=.25, branch="research/paired-domain-geometry", commit=commit,
        npz_sha256=data.encode.sha(path)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
