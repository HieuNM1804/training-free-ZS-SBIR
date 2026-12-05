"""Replace or remove the lexical evidence attributed to patch readouts inside the original B1 query."""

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
from tf_sbir.text_visual_fusion import TextQuery


GRID = [(k, b) for k in (16, 32, 601) for b in (10, 30)]
FAMILIES = ("replace", "subtract", "separate")
SPLITS = data.SPLITS[:2]


def sources():
    return data.sources(Path(__file__), Path(mechanism.__file__))


def name(mode, k, beta):
    return f"{mode}/k{k}/b{beta}"


def select():
    files = [data.OUT / f"revision-pilot-{s}.json" for s in SPLITS]
    records = [evaluate.read(f) for f in files]
    assert all(r["sources"] == sources() for r in records)
    means = {mode: {f"{k},{b}": np.mean([r["scores"][name(mode, k, b)] for r in records], axis=0).tolist()
                    for k, b in GRID} for mode in FAMILIES}
    chosen = {mode: list(map(int, max(table, key=lambda kb: tuple(table[kb])).split(","))) for mode, table in means.items()}
    encode.write_json(data.OUT / "revision-shortlist.json", {"sources": sources(), "means": means, "chosen": chosen,
                      "pilot_sha256": [encode.sha(f) for f in files]})
    print(chosen, flush=True)


@torch.inference_mode()
def run(split, phase):
    data.setup()
    start = time.monotonic()
    spec = {}
    if phase == "full":
        spec = evaluate.read(data.OUT / "revision-shortlist.json")
        assert spec["sources"] == sources()
    pairs = GRID if phase == "pilot" else sorted({tuple(v) for v in spec["chosen"].values()} | {(601, 10)})
    q, g, ql, gl, paths, classes, coverage, idx, meta, err = base.prepare(split, phase, 601, 10)
    model = TextQuery(data.ROOT / "baselines/text601_k8_sum/constants.pt")
    native = F.normalize(q["u"].double(), dim=1)
    native = F.normalize(native - (native @ model.domain) @ model.domain.T, dim=1)
    native = F.normalize(native - (native @ model.common) @ model.common.T, dim=1)
    logits = F.normalize((native @ model.input_basis) * model.input_scale, dim=1) @ model.atoms.T
    through = evaluate.read(base.CACHE / split / "ready.json")["through_chunk"]
    spatial, wrong = torch.empty_like(q["p"]), torch.empty_like(q["p"])
    fields = ("value_control_mix", "coordinate_control_mix")
    for dst, parts in data.sketch_patches([paths["sketch"][j] for j in idx], through, fields):
        spatial[dst], wrong[dst] = (parts[t] for t in fields)
    raw = q["p"].double().log()
    assert raw.isfinite().all() and spatial.min() > 0
    increment = spatial.double().log() - raw
    entropy = mechanism.match_entropy(raw.float(), spatial).double().clamp_min(1e-30).log() - raw
    shuffled = wrong.double().clamp_min(1e-30).log() - raw
    mem = torch.load(base.REF / "anchors.pt", mmap=True, weights_only=True)
    from tf_sbir.single_noun import geometry
    _, _, dual = geometry(mem["native"])
    results = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        v = q["v"][sl] @ g["v"].T
        for k, beta in pairs:
            vals, ids = logits[sl].topk(k, dim=1)
            prior = beta * vals
            innovation = increment[sl].gather(1, ids)
            alt = {"base": prior, "replace": prior + innovation, "subtract": prior - innovation, "separate": prior}
            if phase == "full":
                for mode, sign in (("replace", 1), ("subtract", -1)):
                    alt[mode + "_entropy"] = prior + sign * entropy[sl].gather(1, ids)
                    alt[mode + "_coordinate"] = prior + sign * shuffled[sl].gather(1, ids)
            for mode, score in alt.items():
                p = torch.zeros_like(logits[sl]).scatter_(1, ids, score.softmax(1))
                text = F.normalize((p @ model.output_atoms).float(), dim=1)
                if mode == "separate":
                    word = spatial[sl] @ g["p"].T
                    geom = .5 * (F.normalize(text @ dual, dim=1) @ g["h"].T + v)
                else:
                    word = p.float() @ g["p"].T
                    geom = .5 * (text @ g["u"].T + v)
                results[name(mode, k, beta)].append(data.metric(word * geom, ql[sl], gl, split, canonical=i % 2048 == 0))
        if i % 4096 == 0:
            print(split, phase, i, flush=True)
    arrays = {n: torch.cat(v).numpy() for n, v in results.items()}
    file = data.OUT / f"revision-{phase}-{split}.npz"
    np.savez_compressed(file, **arrays, class_id=ql.numpy(), query_index=idx)
    scores = {n: (100 * a.mean(0, dtype=np.float64)).tolist() for n, a in arrays.items()}
    ci = {}
    for mode, pair in spec.get("chosen", {}).items():
        if mode == "separate":
            continue
        key = name(mode, *pair)
        for control in ("base", mode + "_entropy", mode + "_coordinate"):
            n = name(control, *pair)
            ci[key + "_vs_" + n] = base.ci(arrays[key][:, 0], arrays[n][:, 0], ql.numpy())
    encode.write_json(file.with_suffix(".json"), {"sources": sources(), "phase": phase, "split": split, "scores": scores,
             "queries": len(ql), "photos": len(gl), "coverage": coverage, "classes": classes, "bank": meta["bank_sha256"],
             "anchors": 4096, "seed": 42, "hardware": torch.cuda.get_device_name(), "npz_sha256": encode.sha(file),
             "paired_95ci": ci, "choices": spec.get("chosen", {}), "seconds": time.monotonic() - start, "b1_replay_error": err})
    print(split, sorted([(round(s[0], 4), n) for n, s in scores.items()], reverse=True)[:8], flush=True)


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
