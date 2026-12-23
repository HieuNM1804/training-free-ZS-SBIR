"""Use single-sketch uncertainty in the 2-way noun questions actually asked of each photo."""

import argparse
from collections import defaultdict
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.depiction_uncertainty import measurement as data
from experiments.depiction_uncertainty.targets import index_peers
from experiments.query_cue_dependence import study as base
from experiments.text_visual_fusion import encode, evaluate
from tf_sbir import depiction_uncertainty as model


SPLITS = data.SPLITS[:2]
GATES = ("coverage", "collision")
SCALES = ("mean", "location")
WIDTHS = (8, 16)


def sources():
    return data.sources(Path(__file__), Path(model.__file__), Path(__file__).with_name("targets.py"))


def match_confidence(gap, confidence, weights):
    target = (weights * confidence.abs()).sum(1, keepdim=True)
    lo, hi = torch.zeros_like(target), torch.full_like(target, 8.)
    for _ in range(24):
        t = .5 * (hi + lo)
        magnitude = (weights * (.5 * t * gap).tanh().abs()).sum(1, keepdim=True)
        lo = torch.where(magnitude < target, t, lo)
        hi = torch.where(magnitude < target, hi, t)
    return (.25 * (hi + lo) * gap).tanh()


def select():
    files = [data.OUT / f"pairs-pilot-{s}.json" for s in SPLITS]
    runs = [evaluate.read(f) for f in files]
    assert all(r["sources"] == sources() for r in runs)
    scores = {gate: {f"{k}/{scale}": np.mean([r["scores"][f"{gate}/{k}/{scale}/half"] for r in runs], axis=0).tolist()
                     for scale in SCALES for k in WIDTHS} for gate in GATES}
    chosen = {gate: max(v, key=lambda n: tuple(v[n])) for gate, v in scores.items()}
    encode.write_json(data.OUT / "pairs-shortlist.json", {"sources": sources(), "chosen": chosen, "means": scores,
                      "inputs": [encode.sha(f) for f in files]})
    print(chosen, flush=True)


@torch.inference_mode()
def run(split, phase):
    start = time.monotonic()
    data.setup()
    choices = {}
    if phase == "full":
        lock = evaluate.read(data.OUT / "pairs-shortlist.json")
        assert lock["sources"] == sources()
        choices = lock["chosen"]
    q, g, ql, gl, paths, classes, coverage, idx, meta, err = base.prepare(split, phase, 601, 10)
    words = F.normalize(torch.load(data.ROOT / "baselines/text601_k8_sum/raw-text-bank.pt",
                                  map_location="cuda", weights_only=True)["source"].float(), dim=1)
    qlog = q["p"].log()
    glog = g["p"].log().T.contiguous()
    assert qlog.isfinite().all() and glog.isfinite().all()
    through = evaluate.read(base.CACHE / split / "ready.json")["through_chunk"]
    selected_paths = [paths["sketch"][i] for i in idx]
    results, diagnostic = {}, {}
    peer = mask = None
    if phase == "full":
        peer, mask = index_peers(paths["sketch"], paths["sketch"], True)
    done = 0
    for dst, patch in data.sketch_patches(selected_paths, through, ("directions", "mass", "variation", "value_control_mix"), batch=12):
        text = q["b1_dual"][dst] @ g["h"].T
        visual = q["v"][dst] @ g["v"].T
        geom = .5 * (text + visual)
        collision = patch["value_control_mix"] @ g["p"].T
        displacements = patch["directions"] * patch["variation"][:, None, None]
        mats = {"base/half": collision * geom}
        for k in WIDTHS:
            settings = {gate: list(SCALES) if phase == "pilot" else [choices[gate].split("/")[1]]
                        for gate in GATES if phase == "pilot" or int(choices[gate].split("/")[0]) == k}
            if not settings:
                continue
            mu, nouns = qlog[dst].topk(k, dim=1)
            a, b = torch.triu_indices(k, k, 1, device="cuda")
            gap = mu[:, a] - mu[:, b]
            support = mu.softmax(1)
            weights = support[:, a] * support[:, b]
            weights = weights / weights.sum(1, keepdim=True)
            dirs = words[nouns]
            projected = 100 * (displacements @ dirs.transpose(1, 2))
            projected_wrong = 100 * (displacements.roll(137, 2) @ dirs.transpose(1, 2))
            conf = {"plain": (.5 * gap).tanh()}
            for scale in set(s for ss in settings.values() for s in ss):
                var = model.contrast_variance(projected, patch["mass"], mean_of_parts=scale == "mean")[:, a, b]
                t = (.5 * gap / (1 + (math.pi / 8) * var).sqrt()).tanh()
                conf[scale] = t
                if phase == "full":
                    conf[scale + "_matched"] = match_confidence(gap, t, weights)
                    null = model.contrast_variance(projected_wrong, patch["mass"], mean_of_parts=scale == "mean")[:, a, b]
                    conf[scale + "_shuffled"] = (.5 * gap / (1 + (math.pi / 8) * null).sqrt()).tanh()
            tiles = defaultdict(list)
            for begin in range(0, len(gl), 1024):
                sl = slice(begin, begin + 1024)
                photo = glog[:, sl][nouns]
                choice_photo = (.5 * (photo[:, a] - photo[:, b])).tanh()
                coverage_score = photo.exp().sum(1)
                for gate, scales in settings.items():
                    nomination = coverage_score if gate == "coverage" else collision[:, sl]
                    names = ["plain", *scales]
                    if phase == "full":
                        names += [s + suffix for s in scales for suffix in ("_matched", "_shuffled")]
                    for n in names:
                        affinity = .5 * (1 + ((weights * conf[n])[:, None, :] @ choice_photo)[:, 0])
                        tiles[f"{gate}/{k}/{n}"].append(nomination * affinity)
                    if phase == "full":
                        tiles[f"{gate}/{k}/no_comparison"].append(nomination)
            for tag, tiles_for_arm in tiles.items():
                value = torch.cat(tiles_for_arm, dim=1)
                mats[tag + "/half"] = value * geom
                if phase == "full" and tag.split("/")[2] in SCALES:
                    mats[tag + "/only"] = value
                    mats[tag + "/visual"] = value * visual
            if phase == "full":
                # All candidate-dependent scores already exist. Other sketches enter only this external check.
                valid = mask[dst]
                other = qlog[peer[dst]].gather(2, nouns[:, None, :].expand(-1, valid.shape[1], -1))
                y = ((other[:, :, a] - other[:, :, b]).sigmoid() * valid[:, :, None]).sum(1) / valid.sum(1).clamp_min(1)[:, None]
                for name, t in conf.items():
                    p = (.5 * (t + 1)).clamp(1e-7, 1 - 1e-7)
                    loss = -y * p.log() - (1 - y) * (-p).log1p()
                    values = torch.stack(((loss * weights).sum(1), ((p - y).square() * weights).sum(1)), 1)
                    values[~valid.any(1)] = float("nan")
                    tag = f"{k}/{name}"
                    if tag not in diagnostic:
                        diagnostic[tag] = torch.empty((len(ql), 2))
                    diagnostic[tag][dst] = values.cpu()
        for tag, value in mats.items():
            row = data.metric(value, ql[dst], gl, split, canonical=done == 0 or (done + len(dst)) // 2048 > done // 2048)
            if tag not in results:
                results[tag] = torch.empty((len(ql), 2))
            results[tag][dst] = row
        if done == 0 or (done + len(dst)) // 4096 > done // 4096:
            print(split, phase, done, flush=True)
        done += len(dst)
    assert done == len(ql)
    arr = {tag: v.numpy() for tag, v in results.items()}
    diag = {tag: v.numpy() for tag, v in diagnostic.items()}
    f = data.OUT / f"pairs-{phase}-{split}.npz"
    np.savez_compressed(f, **arr, **{"choice/" + k: a for k, a in diag.items()}, query_index=idx, class_id=ql.numpy())
    scores = {n: (v.mean(0, dtype=np.float64) * 100).tolist() for n, v in arr.items()}
    ci = {}
    for gate, setting in choices.items():
        tag = gate + "/" + setting
        for ctrl in (tag.rsplit("/", 1)[0] + "/plain/half", tag + "_matched/half", "base/half"):
            ci[tag + "_vs_" + ctrl] = base.ci(arr[tag + "/half"][:, 0], arr[ctrl][:, 0], ql.numpy())
    encode.write_json(f.with_suffix(".json"), {"sources": sources(), "phase": phase, "split": split, "scores": scores,
            "queries": len(ql), "photos": len(gl), "coverage": coverage, "classes": classes, "bank": meta["bank_sha256"],
            "anchors": 4096, "seed": 42, "hardware": torch.cuda.get_device_name(), "npz_sha256": encode.sha(f),
            "choices": choices, "choice_diagnostics": {n: np.nanmean(v, axis=0, dtype=np.float64).tolist() for n, v in diag.items()},
            "paired_95ci": ci, "seconds": time.monotonic() - start, "b1_replay_error": err})
    print(split, sorted([(round(v[0], 4), n) for n, v in scores.items()], reverse=True)[:6], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shortlist", action="store_true")
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    args = parser.parse_args()
    if args.shortlist:
        select()
    else:
        run(args.split, args.phase)
