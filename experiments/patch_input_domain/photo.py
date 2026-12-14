"""Reverse the first-block intervention and measure effects on unrelated-query preferences."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.patch_input_domain import intervene, study
from tf_sbir import input_path_intervention as method
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches


data = study.data
CACHE = study.CACHE
ARMS = ("all", "common", "select", "null")


def sources():
    return {**intervene.sources(), **study.capture.study.capture.common.sources(Path(__file__))}


def summarize(a, b, src, ql, gl, split):
    score = a @ b.T
    values = torch.cat([data.metric(score[i:i+64], ql[i:i+64], gl, split, canonical=i == 0)
                        for i in range(0, len(a), 64)])
    common = score.double().mean(0)
    common -= common.mean()
    fraction = float(common.square().mean()/(score-score.mean(1, keepdim=True)).double().square().mean())
    r = study.capture.study.singles(score, src, ql.cuda(), gl.cuda(), torch.zeros(len(b), device="cuda"))
    return torch.cat([values, r[:, 3:8].cpu()], dim=1).numpy(), fraction, float((a-b[src]).mean(0).norm())


@torch.inference_mode()
def run(split, commit):
    data.setup()
    q, g, ql, gl, paths, cls, coverage = data.evaluate.load_split(CACHE, split)
    prior = data.OUT / f"input-{split}.json"
    assert data.evaluate.read(prior)["sources"] == study.sources()
    idx = intervene.probe.pilot(paths["sketch"])
    orig = study.capture.study
    src = orig.match(paths, ql, gl)[idx]
    labels = ql[idx]
    reader = orig.capture.capture.reader()
    bank, digest = orig.capture.capture.reference()
    model = orig.NounMatch(data.ROOT/"baselines/text601_k8_sum", bank)
    raw = {"visual": q["native"], "b1": data.base.historical()(model.b1, q["native"], 601, 30.)}
    c = len(cls)
    masks = torch.nn.functional.one_hot(ql,c).T.double().cuda()
    means = {k: ((1-masks)@t.double()) / (1-masks).sum(1, keepdim=True) for k, t in raw.items()}
    rows = paths["photo"]
    _, sense = study.load(split, rows)
    channel = sense[:, study.model.SENSORY.index("constant_share")].unsqueeze(1)
    mu = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    output = defaultdict(list)
    worst = torch.zeros(5)
    check = 0.
    offset = 0
    for i, b in enumerate(threaded_batches(data.encode.Pixels(CACHE/"pixels", rows), 96, 2, True)):
        pix = b.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float()/255
        streams, errors = method.updates(reader.visual, (pix-mu)/sd)
        worst = torch.maximum(worst, errors.cpu())
        if i%32 == 0:
            expected = g["native"][offset:offset+len(b)]
            check = max(check, float((method.finish(reader, streams["original"])-expected).abs().max()))
        for key in ARMS:
            output[key].append(method.finish(reader, streams[key]))
        offset += len(b)
        if i%32 == 0:
            print(split, offset, check, flush=True)
    assert len(rows) == offset and check < 6e-5 and worst.max() < 1e-4
    fields = {"class_id": labels.numpy(), "source_id": src.cpu().numpy(), "query_index": idx,
              "gallery_class": gl.numpy(), "constant_share": channel.numpy()[:, 0]}
    report = {}
    arms = {"original": g["native"], **{k: torch.cat(v) for k, v in output.items()}}
    for mode, x in raw.items():
        for key, y in arms.items():
            tag = mode+"_"+key
            mat, fraction, gap = summarize(x[idx], y, src, labels, gl, split)
            fields[tag] = mat
            response = (means[mode][gl.cuda()]*y.double()).sum(1, keepdim=True).cpu()
            by_class, pooled = study.correlations(response, channel, gl, c)
            fields[tag+"_response"] = response.numpy()[:, 0]
            fields[tag+"_corr"] = by_class.numpy()[:, 0]
            report[tag] = dict(metrics=(mat[:, :2].mean(0,dtype=float)*100).tolist(),
                source=mat[:, 2:].mean(0,dtype=float).tolist(), preference=fraction, gap=gap,
                pooled=float(pooled[0]), motion=float((y-g["native"]).norm(dim=1).mean()))
            print(tag, report[tag]["metrics"], fraction, gap, float(pooled[0]), flush=True)
    file = data.OUT/f"photo-{split}.npz"
    np.savez_compressed(file, **fields)
    data.encode.write_json(file.with_suffix(".json"), dict(split=split, commit=commit, sources=sources(),
        device=torch.cuda.get_device_name(), branch="research/patch-input-domain", bank=digest,
        coverage=coverage, classes=cls, reference=data.encode.sha(prior), queries=len(idx), photos=len(gl),
        seed=42, replay=check, errors=worst.tolist(), results=report, npz_sha256=data.encode.sha(file)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
