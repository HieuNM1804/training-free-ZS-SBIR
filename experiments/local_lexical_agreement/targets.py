"""Compare two nominated words on target pictures with same-modality negative controls."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.layernorm_fiber import common
from experiments.local_lexical_agreement import diagnose
from experiments.query_cue_dependence import crossover


data = common.data


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, paths, cls, cov, idx, meta, err = data.base.prepare(split, "full", 601, 10)
    original = data.OUT / f"spatial-test-{split}.npz"
    record = data.evaluate.read(original.with_suffix(".json"))
    assert record["npz_sha256"] == data.encode.sha(original) and record["sources"] == diagnose.sources()
    with np.load(original) as prior:
        selections = torch.tensor(prior["choices"], device="cuda")
        valid = prior["eligible"] & prior["change"]
        np.testing.assert_array_equal(idx, prior["query_index"])
        np.testing.assert_array_equal(ql.numpy(), prior["class_id"])
        targets, _, _ = data.source_photos(paths, g["p"])
        np.testing.assert_array_equal(targets.gather(1, selections).cpu().numpy(), prior["source_pair"])
        results, curves = {}, {}
        for rep in range(4):
            perms, _ = crossover.make_assignments(paths["sketch"], ql.numpy(), rep)
            for role, raw in (("sketch", q["p"]), ("photo", targets)):
                for k, order in perms.items():
                    key = role + "/" + k
                    if role == "photo" and k == "instance":
                        assert torch.equal(raw[order], raw)
                    pair = raw[order].gather(1, selections)
                    win = (pair[:, 1] > pair[:, 0]).float() + .5 * (pair[:, 1] == pair[:, 0]).float()
                    curves.setdefault(key, []).append(win.cpu().numpy())
                    if rep == 0 and role == "sketch":
                        target = dict(instance="redraw", other_class="unrelated", **{"class": "class"})[k]
                        np.testing.assert_array_equal(curves[key][0], prior[target + "_win"])
        arrays = {k: np.stack(vals, axis=1) for k, vals in curves.items()}
    for role in ("sketch", "photo"):
        null = arrays[role + "/other_class"][valid].mean(1)
        for k in ("instance", "class", "other_class"):
            key = role + "/" + k
            z = arrays[key][valid].mean(1)
            results[key] = dict(win=100 * float(z.mean(dtype=float)), gain=100 * float((z - null).mean(dtype=float)),
                                interval=data.base.ci(z, null, ql.numpy()[valid]))
    f = data.OUT / f"targets-{split}.npz"
    np.savez_compressed(f, **arrays, valid=valid, class_id=ql.numpy(), query_index=idx)
    data.encode.write_json(f.with_suffix(".json"), dict(split=split, reference=data.encode.sha(original),
        sources={**diagnose.sources(), **common.sources(Path(__file__))}, npz_sha256=data.encode.sha(f),
        bank=meta["bank_sha256"], coverage=cov, results=results, permutations=4, seed=42))
    print(split, results, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    run(p.parse_args().split)
