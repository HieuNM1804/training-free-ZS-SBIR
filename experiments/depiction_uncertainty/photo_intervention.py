"""Factorial analysis of the word and visual cues using the official sketch-to-source-photo relation."""

import argparse
from collections import defaultdict
from pathlib import Path
import re
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.depiction_uncertainty import measurement as data
from experiments.query_cue_dependence import crossover, study as base
from experiments.text_visual_fusion import encode, evaluate


@torch.inference_mode()
def run(split):
    data.setup()
    start = time.monotonic()
    q, g, ql, gl, paths, classes, cov, idx, meta, err = base.prepare(split, "full", 601, 10)
    through = evaluate.read(base.CACHE / split / "ready.json")["through_chunk"]
    words = torch.empty_like(q["p"])
    for dst, part in data.sketch_patches(paths["sketch"], through, ("value_control_mix",)):
        words[dst] = part["value_control_mix"]
    by_source = defaultdict(list)
    for j, path in enumerate(paths["photo"]):
        f = Path(path)
        by_source[(f.parent.name, f.stem)].append(j)
    owners = [by_source[(Path(p).parent.name, re.sub(r"-[0-9]+$", "", Path(p).stem))] for p in paths["sketch"]]
    assert all(owners)
    width = max(map(len, owners))
    ids = torch.zeros((len(owners), width), dtype=torch.long)
    counts = torch.zeros_like(ids, dtype=torch.bool)
    for j, group in enumerate(owners):
        ids[j, :len(group)] = torch.tensor(group)
        counts[j, :len(group)] = True
    source = F.normalize((g["v"][ids.cuda()] * counts.cuda()[:, :, None]).sum(1), dim=1)
    assignments, _ = crossover.make_assignments(paths["sketch"], ql.numpy(), 0)
    peer, different, alien = (assignments[k] for k in ("instance", "class", "other_class"))
    results = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        text = q["b1_dual"][sl] @ g["h"].T
        original_w = words[sl] @ g["p"].T
        redraw_w = words[peer[sl]] @ g["p"].T
        visuals = {"query": q["v"][sl], "redraw": q["v"][peer[sl]], "other_instance_sketch": q["v"][different[sl]],
                   "source_photo": source[sl], "other_instance_photo": source[different[sl]], "other_class_photo": source[alien[sl]]}
        for name, v in visuals.items():
            geometry = v @ g["v"].T
            score = original_w * .5 * (text + geometry)
            results["original_words/" + name].append(data.metric(score, ql[sl], gl, split, canonical=i % 2048 == 0))
            if name in ("query", "source_photo"):
                results["redraw_words/" + name].append(data.metric(redraw_w * .5 * (text + geometry), ql[sl], gl, split,
                                                                    canonical=i % 2048 == 0))
                results["visual_only/" + name].append(data.metric(geometry, ql[sl], gl, split, canonical=i % 2048 == 0))
        if i % 4096 == 0:
            print(split, i, flush=True)
    arr = {n: torch.cat(v).numpy() for n, v in results.items()}
    ref = arr["original_words/query"][:, 0]
    ci = {n: base.ci(a[:, 0], ref, ql.numpy()) for n, a in arr.items() if n.startswith(("original_words", "redraw_words"))}
    diff_new = arr["redraw_words/source_photo"][:, 0] - arr["original_words/source_photo"][:, 0]
    diff_old = arr["redraw_words/query"][:, 0] - ref
    ci["factorial_interaction"] = base.ci(diff_new, diff_old, ql.numpy())
    scores = {n: (100 * a.mean(0, dtype=np.float64)).tolist() for n, a in arr.items()}
    f = data.OUT / f"photo-intervention-{split}.npz"
    np.savez_compressed(f, **arr, query_index=idx, class_id=ql.numpy(), source_row_id=ids.numpy(),
                        source_row_valid=counts.numpy(), **{"permutation/" + k: v for k, v in assignments.items()})
    encode.write_json(f.with_suffix(".json"), {"diagnostic_only": True, "split": split, "sources": data.sources(Path(__file__),
                      Path(crossover.__file__)), "scores": scores, "paired_95ci": ci, "source_joined": len(owners),
                      "queries": len(ql), "photos": len(gl), "coverage": cov, "classes": classes, "bank": meta["bank_sha256"],
                      "seed": 42, "hardware": torch.cuda.get_device_name(), "npz_sha256": encode.sha(f), "b1_replay_error": err,
                      "seconds": time.monotonic() - start})
    print(split, scores, ci, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=data.SPLITS[:2], required=True)
    run(p.parse_args().split)
