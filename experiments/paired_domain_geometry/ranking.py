"""Post-hoc variance and class exclusion for true pairwise score differences."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.paired_domain_geometry import intervene, study
from tf_sbir import ranking_anova


data = study.data


def sources():
    return {**intervene.sources(), **study.capture.common.sources(Path(__file__), Path(ranking_anova.__file__))}


@torch.inference_mode()
def run(split, commit):
    x, u, mem, ql, gl, src, cls, coverage, meta, error = intervene.setup(split)
    q, g, _, _, _, _, _ = data.evaluate.load_split(study.CACHE, split)
    reference, _ = study.capture.capture.reference()
    memory = study.NounMatch(data.ROOT / "baselines/text601_k8_sum", reference)
    n = len(ql)
    mlp = x[n:, 2:25:2].sum(1)
    mean = mem["parts"][:, 2:25:2].double().mean(0).sum(0).float().cuda()
    new = F.normalize(u[n:] - (mlp - mean))
    delta = new-u[n:]
    text = data.base.historical()(memory.b1, q["native"], 601, 30.)
    ref = reference["native"].cuda().mean(0)
    style = (memory.draw - memory.photo).mean(0)
    probes = {"seen": ref, "seen_plus_text": ref + style, "seen_minus_text": ref-style}
    arrays = {"source_id": src.cpu().numpy(), "class_id": ql.numpy()}
    report = {}
    for name, query, gallery, anchors in (
            ("visual", u[:n], u[n:], probes), ("visual_change", u[:n], delta, probes),
            ("visual_changed", u[:n], new, probes), ("b1", text, u[n:], probes),
            ("b1_change", text, delta, probes), ("b1_changed", text, new, probes),
            ("patch", q["patch"], g["patch"], {"seen": reference["patch"].cuda().mean(0)}),
            ("words", (100*(q["native"] @ memory.draw.T)).softmax(1),
             (100*(g["native"] @ memory.photo.T)).softmax(1), {})):
        rows = ranking_anova.energies(query, gallery, ql.cuda(), src, anchors)
        values = torch.stack(list(rows.values()), 1).cpu().numpy()
        arrays[name] = values
        shares = {}
        for k, val in zip(rows, values.mean(0), strict=True):
            shares[k] = float(val)
        report[name] = shares
        print(name, *[round(val/shares["total"], 4) for val in shares.values()], flush=True)
    path = data.OUT / f"anova-{split}.npz"
    np.savez_compressed(path, **arrays)
    data.encode.write_json(path.with_suffix(".json"), dict(split=split, classes=cls, coverage=coverage,
        reference=data.encode.sha(data.OUT/"reference.json"), results=report, sources=sources(),
        queries=n, photos=len(gl), replay=error, device=torch.cuda.get_device_name(), bank=meta["bank"],
        label_diagnostic=True, branch="research/paired-domain-geometry", commit=commit,
        npz_sha256=data.encode.sha(path)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
