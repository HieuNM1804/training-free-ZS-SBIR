"""Measure transfer to a source photo and test which lexical contrasts fluctuate across real drawings."""

import argparse
from collections import defaultdict
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F

from experiments.depiction_uncertainty import measurement as data
from experiments.query_cue_dependence import study as base
from experiments.text_visual_fusion import encode, evaluate
from tf_sbir import depiction_uncertainty as mechanism


def key(path, sketch):
    p = Path(path)
    return p.parent.name, re.sub(r"-[0-9]+$", "", p.stem) if sketch else p.stem


def index_peers(queries, donors, same_role):
    by_source = defaultdict(list)
    for i, path in enumerate(donors):
        by_source[key(path, same_role)].append(i)
    groups = [[j for j in by_source[key(path, True)] if not same_role or i != j]
              for i, path in enumerate(queries)]
    width = max(len(group) for group in groups)
    ix = torch.zeros((len(groups), width), dtype=torch.long)
    mask = torch.zeros_like(ix, dtype=torch.bool)
    for i, ids in enumerate(groups):
        ix[i, :len(ids)] = torch.tensor(ids)
        mask[i, :len(ids)] = True
    return ix.cuda(), mask.cuda()


def masked_mean(x, mask):
    return (x * mask[:, :, None]).sum(1) / mask.sum(1).clamp_min(1)[:, None]


def rank_correlation(a, b):
    # All quantities are continuous. Handle exact ties by using their common midrank.
    def ranks(x):
        diff = x[:, :, None] - x[:, None, :]
        rank = (diff > 0).sum(2) + .5 * (diff == 0).sum(2)
        return F.normalize(rank - rank.mean(1, keepdim=True), dim=1)
    return (ranks(a) * ranks(b)).sum(1)


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, paths, classes, cov, idx, meta, err = base.prepare(split, "full", 601, 10)
    raw = torch.load(data.ROOT / "baselines/text601_k8_sum/raw-text-bank.pt", map_location="cuda", weights_only=True)
    draw = F.normalize(raw["source"].float(), dim=1)
    photo = F.normalize(raw["target"].float(), dim=1)
    logits = q["p"].log()
    assert logits.isfinite().all() and (logits.softmax(1) - q["p"]).abs().max() < 3e-7
    pred = {"native": q["p"], "photo_prompt": (100 * (q["u"] @ photo.T)).softmax(1),
            "exact": torch.empty_like(q["p"]), "value": torch.empty_like(q["p"])}
    sq, sqmask = index_peers(paths["sketch"], paths["sketch"], True)
    gp, gmask = index_peers(paths["sketch"], paths["photo"], False)
    observed = {}
    fields = ("directions", "mass", "variation", "exact_mix", "value_control_mix")
    upper = torch.triu_indices(8, 8, 1, device="cuda")
    through = evaluate.read(base.CACHE / split / "ready.json")["through_chunk"]
    for dst, local in data.sketch_patches(paths["sketch"], through, fields, batch=64):
        pred["exact"][dst] = local["exact_mix"]
        pred["value"][dst] = local["value_control_mix"]
        words = logits[dst].topk(8, dim=1).indices
        words_a = draw[words]
        words_b = photo[words]
        i, j = upper
        a = words_a[:, i] - words_a[:, j]
        b = words_b[:, i] - words_b[:, j]
        shift = a - b
        drift = F.normalize(shift, dim=2)
        common = .5 * (a + b)
        keep = F.normalize(common - (common * drift).sum(2, keepdim=True) * drift, dim=2)
        delta = q["u"][sq[dst]] - q["u"][dst, None]
        valid = sqmask[dst]
        def squared(direction):
            return masked_mean((delta @ direction.transpose(1, 2)).square(), valid)
        change = 10000 * squared(a)
        length = a.square().sum(2).clamp_min(1e-8)
        z = local["directions"] * local["variation"][:, None, None]
        for tag, dirs in (("patch", z), ("wrong", z.roll(137, 2))):
            part = 100 * (dirs @ words_a.transpose(1, 2))
            var = mechanism.contrast_variance(part, local["mass"])[:, i, j]
            values = {tag + "_rank": rank_correlation(var, change),
                      tag + "_rank_after_length": rank_correlation(var / length, change / length)}
            for name, tensor in values.items():
                if name not in observed:
                    observed[name] = torch.empty(len(ql), device="cuda")
                observed[name][dst] = tensor
        for name, tensor in (("lexicon_length_rank", rank_correlation(length, change)),
                             ("drift_squared", squared(drift).mean(1)),
                             ("content_squared", squared(keep).mean(1))):
            if name not in observed:
                observed[name] = torch.empty(len(ql), device="cuda")
            observed[name][dst] = tensor
    for name in ("exact", "value", "photo_prompt"):
        pred[name + "_entropy"] = mechanism.match_entropy(logits, pred[name])
    redraw, redraw_valid = data.peer_target(paths["sketch"], q["p"])
    matched = masked_mean(g["p"][gp], gmask)
    raw_classes = gl.to(g["p"].device)
    n = torch.bincount(raw_classes)
    totals = g["p"].new_zeros((len(classes), g["p"].shape[1]), dtype=torch.float64)
    totals.index_add_(0, raw_classes, g["p"].double())
    source_count = gmask.sum(1)
    other = (totals[ql.to(raw_classes.device)] - matched.double() * source_count[:, None])
    other /= (n[ql.to(raw_classes.device)] - source_count)[:, None]
    ys = {"redraw": (redraw, redraw_valid), "source_photo": (matched, source_count > 0),
          "other_photo_of_class": (other.float(), torch.ones_like(redraw_valid))}
    arrays, summary = {}, {}
    for name, (y, valid) in ys.items():
        assert (y[valid].sum(1) - 1).abs().max() < 5e-6
        for arm, p in pred.items():
            loss = torch.stack((-(y * p.clamp_min(1e-30).log()).sum(1), (p - y).square().sum(1)), 1)
            loss[~valid] = float("nan")
            arrays[name + "/" + arm] = loss.cpu().numpy()
            summary[name + "/" + arm] = loss[valid].double().mean(0).cpu().tolist()
    for k, v in observed.items():
        v[~redraw_valid] = float("nan")
        arrays[k] = v.cpu().numpy()
        summary[k] = float(v[redraw_valid].double().mean())
    ids = redraw_valid.cpu().numpy()
    intervals = {}
    for x, y in (("patch_rank_after_length", "wrong_rank_after_length"), ("drift_squared", "content_squared")):
        intervals[x + "_minus_" + y] = [v / 100 for v in base.ci(arrays[x][ids], arrays[y][ids], ql.numpy()[ids])]
    f = data.OUT / f"targets-{split}.npz"
    np.savez_compressed(f, **arrays, redraw_valid=ids, source_count=source_count.cpu().numpy(), class_id=ql.numpy(),
                        query_index=idx)
    encode.write_json(f.with_suffix(".json"), {"split": split, "diagnostic_only": True,
                      "sources": data.sources(Path(__file__), Path(mechanism.__file__)),
                      "bank": meta["bank_sha256"], "queries": len(ql), "photos": len(gl), "coverage": cov,
                      "redraw_eligible": int(redraw_valid.sum()), "source_joined": int((source_count > 0).sum()),
                      "summary": summary, "paired_95ci": intervals, "npz_sha256": encode.sha(f),
                      "seed": 42, "hardware": torch.cuda.get_device_name()})
    print(split, summary, intervals, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=data.SPLITS[:2], required=True)
    run(p.parse_args().split)
