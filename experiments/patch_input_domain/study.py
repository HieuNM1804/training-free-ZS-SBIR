"""Does a constant-patch readout explain differences in which photo CLIP favors?"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.patch_input_domain import capture


data = capture.data
model = capture.model
CACHE = capture.CACHE


def sources():
    return {**capture.sources(), **capture.study.capture.common.sources(Path(__file__))}


def load(split, paths):
    first = data.evaluate.read(CACHE/"seen/ready.json")["through_chunk"]
    end = data.evaluate.read(CACHE/split/"ready.json")["through_chunk"]
    pos = {p: i for i, p in enumerate(paths)}
    assert len(paths) == len(pos)
    seen = set()
    fields = {}
    sig = capture.sources()
    for i in range(first, end):
        rows = data.evaluate.read(CACHE / f"chunk-{i:04}.json")
        pairs = [(j, pos[p]) for j, p in enumerate(rows) if p in pos]
        if not pairs:
            continue
        pack = torch.load(capture.DEST / f"{i:04}.pt", weights_only=True, mmap=True)
        assert pack["signature"] == (sig, data.encode.rows_digest(rows))
        src, dst = map(list, zip(*pairs))
        assert not seen.intersection(dst)
        seen.update(dst)
        for tag in ("attn", "sense"):
            arr = pack[tag]
            if tag not in fields:
                fields[tag] = torch.empty(len(paths), *arr.shape[1:])
            fields[tag][dst] = arr[src]
    assert len(seen) == len(paths)
    return fields["attn"].double(), fields["sense"].double()


def correlations(y, x, labels, count):
    # Center only within the class, after scoring. No feature modification.
    groups = torch.nn.functional.one_hot(labels, count).T.double()
    def demean(v):
        return v-(groups@v / groups.sum(1, keepdim=True))[labels]
    x = demean(x)
    y = demean(y)
    num = groups @ (x*y)
    den = ((groups @ x.square()) * (groups @ y.square())).sqrt()
    return num / den.clamp_min(1e-20), num.sum(0)/(x.square().sum(0)*y.square().sum(0)).sqrt().clamp_min(1e-20)


@torch.inference_mode()
def run(split, commit):
    data.setup()
    q, g, ql, gl, paths, classes, coverage = data.evaluate.load_split(CACHE, split)
    src = capture.study.match(paths, ql, gl).cpu()
    n, c = len(ql), len(classes)
    attn, sense = load(split, paths["sketch"]+paths["photo"])
    assert torch.isfinite(attn).all() and torch.isfinite(sense).all()
    rows = {"sketch": torch.arange(n), "source": n+src, "gallery": n+torch.arange(len(gl))}
    values = {"class_id": ql.numpy(), "gallery_class": gl.numpy(), "source_id": src.numpy()}
    summary = {}
    for side, ix in rows.items():
        h, s = attn[ix], sense[ix]
        summary[side] = {**dict(zip(model.METRICS, h.mean((0, 1)).tolist(), strict=True)),
                         **dict(zip(model.SENSORY, s.mean(0).tolist(), strict=True))}
        labels = ql if side != "gallery" else gl
        groups = torch.nn.functional.one_hot(labels, c).T.double()
        values[side+"_stats"] = ((groups @ h.flatten(1))/groups.sum(1, keepdim=True)).reshape(
            c, h.shape[1], h.shape[2]).numpy()
        values[side+"_sensory"] = (groups@s / groups.sum(1, keepdim=True)).numpy()
        values[side+"_sizes"] = groups.sum(1).numpy()
    # Candidate-specific effects of the *mean* sketch after excluding every
    # sketch of that candidate's class. Computed only after fixed CLIP readouts.
    modes = {"native": (q["native"], g["native"]), "patch": (q["patch"], g["patch"])}
    ref = capture.study
    bank, digest = ref.capture.capture.reference()
    memory = ref.NounMatch(data.ROOT/"baselines/text601_k8_sum", bank)
    modes["b1"] = data.base.historical()(memory.b1, q["native"], 601, 30.), g["native"]
    features = torch.cat([sense[n:], attn[n:].mean(1)], 1)
    correlations_out = {}
    for mode, (a, b) in modes.items():
        weights = torch.nn.functional.one_hot(ql, c).T.double().cuda()
        other = ((1-weights) @ a.double()) / (1-weights).sum(1, keepdim=True)
        y = (b.double()*other[gl.cuda()]).sum(1, keepdim=True).cpu()
        corr, pooled = correlations(y, features, gl, c)
        values[mode+"_corr"] = corr.numpy()
        correlations_out[mode] = dict(zip(model.SENSORY+model.METRICS, pooled.tolist(), strict=True))
    file = data.OUT/f"input-{split}.npz"
    np.savez_compressed(file, **values)
    print(split, "sketch minus source", {k: round(summary["sketch"][k]-summary["source"][k], 4)
              for k in summary["sketch"]}, flush=True)
    print("native within-class correlations", correlations_out["native"], flush=True)
    data.encode.write_json(file.with_suffix(".json"), dict(split=split, queries=n, photos=len(gl), classes=classes,
        coverage=coverage, sources=sources(), bank=digest, results=summary, correlations=correlations_out,
        device=torch.cuda.get_device_name(), branch="research/patch-input-domain", commit=commit,
        columns=model.METRICS, sensory=model.SENSORY, label_diagnostic=True, npz_sha256=data.encode.sha(file)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
