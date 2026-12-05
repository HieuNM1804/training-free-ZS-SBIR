"""Test whether measured word-contrast variance predicts independent depictions and helps retrieval."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.depiction_uncertainty import measurement as data
from experiments.query_cue_dependence import study as base
from experiments.text_visual_fusion import encode, evaluate
from tf_sbir import depiction_uncertainty as mechanism
from tf_sbir.text_visual_fusion import TextQuery, check_file


FAMILIES = {"raw": ("joint", "visual"), "b1_wide": ("rebuilt",), "b1_sparse": ("rebuilt",)}
SCALES = ("location", "mean")
SHORTLIST = data.OUT / "uncertainty-shortlist.json"


def hashes():
    return data.sources(Path(__file__), Path(mechanism.__file__))


def select():
    paths = [data.OUT / f"uncertainty-pilot-{s}.json" for s in data.SPLITS[:2]]
    records = [evaluate.read(p) for p in paths]
    assert all(r["sources"] == hashes() for r in records)
    chosen, means = {}, {}
    for family, settings in FAMILIES.items():
        for setting in settings:
            key = family + "/" + setting
            means[key] = {scale: np.mean([r["scores"][f"{family}/{scale}/{setting}"] for r in records], axis=0).tolist()
                          for scale in SCALES}
            chosen[key] = max(SCALES, key=lambda scale: tuple(means[key][scale]))
    encode.write_json(SHORTLIST, {"choices": chosen, "means": means, "sources": hashes(),
                                  "inputs": [encode.sha(p) for p in paths]})
    print(chosen, flush=True)


def predict(q, paths, idx, split, model, choices):
    raw_bank = data.ROOT / "baselines/text601_k8_sum/raw-text-bank.pt"
    check_file(raw_bank, "c7ef4b484b47cac539b3127a4f19c7eda3ea48efd7892f4e7e761d43950a0b1e")
    words = torch.load(raw_bank, map_location="cuda", weights_only=True)["source"]
    reader = mechanism.NounLogits(model, words)
    through = evaluate.read(base.CACHE / split / "ready.json")["through_chunk"]
    selected_paths = [paths["sketch"][i] for i in idx]
    all_p = {}
    for dst, x in data.sketch_patches(selected_paths, through, ("mass", "variation", "directions"), batch=16):
        mass = x["mass"]
        assert (mass.sum(1) - 1).abs().max() < 1e-5
        displacements = x["variation"][:, None, None] * x["directions"]
        for family in FAMILIES:
            controls = {v for k,v in choices.items() if k.split("/")[0] == family}
            reference_log_probability = q["p"][dst].log()
            assert reference_log_probability.isfinite().all()
            estimates = reader.read(family, q["u"][dst], displacements, mass, controls, reference_log_probability)
            for tag, p in estimates.items():
                name = family + "/" + tag
                if name not in all_p:
                    all_p[name] = torch.empty_like(q["p"])
                all_p[name][dst] = p
    assert (all_p["raw/base"] - q["p"]).abs().max() < 3e-7
    all_p["raw/base"] = q["p"]
    assert (all_p["b1_wide/base"] - q["b1_p"]).abs().max() < 2e-6
    ref = base.historical()(model, q["u"], 16, 30)
    replay = F.normalize((all_p["b1_sparse/base"].double() @ model.output_atoms).float(), dim=1)
    error = float((ref - replay).abs().max())
    assert error < 3e-6, error
    return all_p, error


@torch.inference_mode()
def run(split, phase):
    data.setup()
    start = time.monotonic()
    if split == "tuberlin":
        lock = evaluate.read(data.OUT / "decision.json")
        assert lock["sources"] == hashes() and phase == "full"
        choices = lock["choices"]
    elif phase == "full":
        lock = evaluate.read(SHORTLIST)
        assert lock["sources"] == hashes()
        choices = lock["choices"]
    else:
        choices = {}
    q, g, ql, gl, paths, classes, coverage, idx, meta, err = base.prepare(split, phase, 601, 10)
    model = TextQuery(data.ROOT / "baselines/text601_k8_sum/constants.pt")
    predicted, sparse_error = predict(q, paths, idx, split, model, choices)
    print(split, phase, "predictions ready", round(time.monotonic() - start, 1), flush=True)
    results = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        vis = q["v"][sl] @ g["v"].T
        joint = .75 * (q["b1_dual"][sl] @ g["h"].T) + .25 * vis
        for family, settings in FAMILIES.items():
            for setting in settings:
                if phase == "pilot":
                    tags = ("base", *SCALES)
                else:
                    scale = choices[family + "/" + setting]
                    tags = ("base", scale, scale + "_entropy", scale + "_isotropic", scale + "_shuffled")
                for tag in tags:
                    p = predicted[family + "/" + tag][sl]
                    word = p @ g["p"].T
                    if setting == "rebuilt":
                        text = F.normalize((p.double() @ model.output_atoms).float(), dim=1)
                        geometry = .5 * (text @ g["u"].T + vis)
                    else:
                        geometry = vis if setting == "visual" else joint
                    score = word * geometry
                    arm = "/".join((family, tag, setting))
                    result = data.metric(score, ql[sl], gl, split,
                                         canonical=i % 2048 == 0 or (split == "tuberlin" and arm == lock["primary"]))
                    results[arm].append(result)
        if i % 4096 == 0:
            print(split, phase, i, flush=True)
    diag, intervals = {}, {}
    valid = np.zeros(len(ql), dtype=bool)
    if phase == "full" and split in data.SPLITS[:2]:
        for family in FAMILIES:
            outputs = {k: v for k, v in predicted.items() if k.split("/")[0] == family}
            values, valid = data.predictive_scores(paths["sketch"], predicted[family + "/base"], outputs)
            diag.update(values)
            for tag in outputs:
                control = tag + "_entropy"
                if control not in outputs:
                    continue
                intervals[tag] = {
                    col: [x / 100 for x in base.ci(values[tag][valid, j], values[control][valid, j], ql.numpy()[valid])]
                    for j, col in enumerate(("cross_entropy", "squared_distance"))
                }
    data.write("uncertainty-" + phase, split, results, diag, valid, ql, gl, idx, classes, coverage,
               hashes(), meta["bank_sha256"], {"phase": phase, "choices": choices, "b1_replay_error": err,
               "sparse_b1_replay_error": sparse_error, "peer_paired_95ci": intervals,
               "peer_target": "other drawings' native posterior from the same lexical head",
               "seconds": time.monotonic() - start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=data.SPLITS)
    parser.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--shortlist", action="store_true")
    args = parser.parse_args()
    if args.shortlist:
        select()
    else:
        run(args.split, args.phase)
