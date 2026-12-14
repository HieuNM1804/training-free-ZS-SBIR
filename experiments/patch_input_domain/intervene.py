"""Can the first attention update explain the tendency to prefer the same photo?"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.patch_input_domain import study
from experiments.paired_domain_geometry import probe
from tf_sbir import input_path_intervention as paths_model
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches


data = study.data
CACHE = study.CACHE


def sources():
    return {**study.sources(), **study.capture.study.capture.common.sources(
        Path(__file__), Path(paths_model.__file__), Path(probe.__file__))}


@torch.inference_mode()
def encode(reader, rows):
    mu = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    hist = defaultdict(list)
    errors = []
    for raw in threaded_batches(data.encode.Pixels(CACHE/"pixels", rows), 64, 2, True):
        pix = raw.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float()/255
        streams, check = paths_model.updates(reader.visual, (pix-mu)/sd)
        for tag, h in streams.items():
            hist[tag].append(paths_model.finish(reader, h))
        errors.append(check.cpu())
    worst = torch.stack(errors).max(0).values
    assert worst.max() < 1e-4, worst
    return {k: torch.cat(v) for k, v in hist.items()}, worst.tolist()


@torch.inference_mode()
def run(split, commit):
    data.setup()
    q, g, ql, gl, paths, classes, coverage = data.evaluate.load_split(CACHE, split)
    idx = probe.pilot(paths["sketch"])
    orig = study.capture.study
    src = orig.match(paths, ql, gl)[idx]
    ql = ql[idx]
    reader = orig.capture.capture.reader()
    bank, digest = orig.capture.capture.reference()
    memory = orig.NounMatch(data.ROOT/"baselines/text601_k8_sum", bank)
    prior = data.base.historical()
    arms, errors = encode(reader, [paths["sketch"][i] for i in idx])
    replay = float((arms["original"]-q["native"][idx]).abs().max())
    assert replay < 6e-5
    a = {}
    for tag, x in arms.items():
        a["visual_"+tag] = x
        a["b1_"+tag] = prior(memory.b1, x, 601, 30.)
    fields = {"query_index": idx, "class_id": ql.numpy(), "source_id": src.cpu().numpy()}
    summary = {}
    gallery = g["native"]
    for key, x in a.items():
        score = x @ gallery.T
        metrics = []
        for i in range(0, len(ql), 64):
            sl = slice(i, i+64)
            metrics.append(data.metric(score[sl], ql[sl], gl, split, canonical=(i == 0)))
        values = torch.cat(metrics).numpy()
        masks = ql.cuda()[:, None] == gl.cuda()[None]
        common = score.double().mean(0)
        common -= common.mean()
        energy = (score-score.mean(1, keepdim=True)).double().square().mean()
        fraction = float(common.square().mean()/energy)
        offset = torch.zeros(len(gl), device="cuda")
        single = orig.singles(score, src, ql.cuda(), gl.cuda(), offset)
        within, counts = orig.model.analyze(score[:, src], src, ql.cuda(), offset[src])
        pairs = ((within*counts[..., None]).sum(0)/counts.sum(0)[:, None]).cpu().numpy()
        delta = ((x-a[key.split("_")[0]+"_original"]).norm(dim=1)).mean()
        fields[key] = values
        fields[key+"_ranks"] = single[:, 3:8].cpu().numpy()
        fields[key+"_pairs"] = within[:, 0].float().cpu().numpy()
        fields["counts"] = counts[:, 0].cpu().numpy()
        true = score.masked_fill(~masks, 0).sum(1)/masks.sum(1)
        false = score.masked_fill(masks, 0).sum(1)/(~masks).sum(1)
        summary[key] = dict(metrics=(values.mean(0, dtype=float)*100).tolist(),
            preference=fraction, mean_motion=float(delta), gap=float((x-gallery[src]).mean(0).norm()),
            mean_margin=float((true-false).mean()), source=single[:, 3:8].double().mean(0).tolist(),
            within=dict(zip(orig.model.COLUMNS, pairs[0].tolist(), strict=True)))
        print(key, summary[key]["metrics"], round(fraction, 5), round(summary[key]["gap"], 5), flush=True)
    f = data.OUT/f"pilot-{split}.npz"
    np.savez_compressed(f, **fields)
    data.encode.write_json(f.with_suffix(".json"), dict(sources=sources(), split=split, classes=classes,
        coverage=coverage, queries=len(idx), photos=len(gl), seed=42, replay=replay, errors=errors,
        bank=digest, results=summary, branch="research/patch-input-domain", commit=commit, pair_columns=orig.model.COLUMNS,
        single_columns=orig.SINGLES[3:8], device=torch.cuda.get_device_name(), npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
