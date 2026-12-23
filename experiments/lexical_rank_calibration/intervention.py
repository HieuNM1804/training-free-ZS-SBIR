"""Change noun identity and confidence separately while B1 and the visual score stay fixed."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch

from experiments.lexical_rank_calibration import common as data
from experiments.query_cue_dependence import crossover


def exchange(original, donor):
    mass, order = original.sort(dim=1, descending=True, stable=True)
    other_mass, other_order = donor.sort(dim=1, descending=True, stable=True)
    top = other_order[:, :1]
    position = (order == top).int().argmax(dim=1, keepdim=True)
    changed = order.clone()
    changed.scatter_(1, position, order[:, :1])
    changed[:, :1] = top
    return {"all": donor, "identity": data.ranks_with_weights(other_order, mass),
            "confidence": data.ranks_with_weights(order, other_mass),
            "top_identity": data.ranks_with_weights(changed, mass)}, position[:, 0] + 1


@torch.inference_mode()
def run(split):
    start = time.monotonic()
    data.setup()
    q, g, p, ql, gl, paths, classes, coverage, idx, meta, err, _ = data.prepare(split, "full")
    ref, ids, mask = data.source_photos(paths, g["p"])
    perms, _ = crossover.make_assignments(paths["sketch"], ql.numpy(), 0)
    cls = gl.to(ref.device)
    counts = torch.bincount(cls)
    sums = torch.zeros((len(classes), ref.shape[1]), dtype=torch.float64, device=ref.device)
    sums.index_add_(0, cls, g["p"].double())
    denom = torch.from_numpy(mask.sum(1)).to(ref.device)
    average = ((sums[ql.cuda()] - ref.double() * denom[:, None]) / (counts[ql.cuda()] - denom)[:, None]).float()
    queries, positions = {"observed": p}, {}
    for name, donor in (("redraw", p[perms["instance"]]), ("source", ref), ("class_photos", average)):
        arms, pos = exchange(p, donor)
        positions[name] = pos.cpu().numpy()
        for mode, feature in arms.items():
            queries[name + "/" + mode] = feature
    results = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        b = q["b1_dual"][sl] @ g["h"].T
        v = q["v"][sl] @ g["v"].T
        fixed = .5 * (b + v)
        for name, x in queries.items():
            w = x[sl] @ g["p"].T
            results[name].append(data.metric(w * fixed, ql[sl], gl, split, canonical=i % 2048 == 0))
        if i % 4096 == 0:
            print(split, i, flush=True)
    arr = {n: torch.cat(v).numpy()[:, 0] for n, v in results.items()}
    ci = {n: data.base.ci(a, arr["observed"], ql.numpy()) for n, a in arr.items() if n != "observed"}
    for donor in ("redraw", "source", "class_photos"):
        ci[donor + "/identity_minus_confidence"] = data.base.ci(arr[donor + "/identity"], arr[donor + "/confidence"], ql.numpy())
    extra = {"diagnostic_only": True, "source_joined": len(ref), "b1_replay_error": err,
             "top_coverage": {n: {str(k): float((a <= k).mean()) for k in (1, 4, 8, 16, 32)} for n, a in positions.items()},
             "paired_95ci": ci, "seconds": time.monotonic() - start}
    data.save("intervention", split, results, ql, gl, idx, classes, coverage, meta,
              data.sources(Path(__file__), Path(crossover.__file__)), extra,
              {"donor_top_rank/" + n: a for n, a in positions.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=data.SPLITS, required=True)
    run(parser.parse_args().split)
