"""Can the category comparison forget absolute layout without losing its geometry?"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.patch_relation_geometry import cross, study
from tf_sbir import displacement_quotient as model
from tf_sbir import patch_relation_geometry as grid


data = study.data


def sources():
    return {**cross.sources(), **study.original.capture.common.sources(Path(__file__), Path(model.__file__))}


def rows(name, score, src, ql, gl, split):
    stats = study.original.singles(score, src, ql.cuda(), gl.cuda(), torch.zeros(len(gl), device="cuda"))
    values = []
    for i in range(0, len(ql), 64):
        sl = slice(i, i+64)
        values.append(data.metric(score[sl], ql[sl], gl, split, canonical=i % 4096 == 0))
    mat = torch.cat(values).numpy()
    info = dict(metrics=(100*mat.mean(0, dtype=float)).tolist(), misses=int((mat[:, 1] == 0).sum()),
                source=stats[:, 3:8].double().mean(0).tolist())
    print(name, info["metrics"], info["misses"], info["source"][2], flush=True)
    return {name: mat, name+"_single": stats[:, 3:8].cpu().numpy()}, info


@torch.inference_mode()
def run(split, commit):
    data.setup()
    q, g, cov, src, ql, gl, paths, cls, coverage, idx, meta, err, replay = cross.inputs(split)
    feature = study.load(paths["sketch"]+paths["photo"], split)
    unit = feature["site"]
    relations = grid.PatchRelations(device="cuda")
    new, profile, amount = model.controls(unit, relations.partial)
    null = model.descriptor(unit, relations.scrambled)
    error = float((profile @ relations.partial.float().T - feature["lag_effect"]).abs().max())
    assert error < 1e-4 and (new.norm(2, 1)-1).abs().max() < 1e-5
    del feature
    fields = dict(query_index=idx, class_id=ql.numpy(), source_id=src.cpu().numpy())
    n = len(ql)
    base = torch.cat([cross.similarities(q, g, cov, slice(i, i+128))["local"] for i in range(0, n, 128)])
    report = {}
    for key, axis in (("quotient", new), ("null_quotient", null), ("profile", profile), ("full_site", unit)):
        multiplier = torch.cat([cross.score_pair(axis, n, slice(i, i+128)) for i in range(0, n, 128)])
        scores, info = rows(key, base * multiplier, src, ql, gl, split)
        fields.update(scores)
        report[key] = info
        del multiplier
    output = data.OUT / f"quotient-{split}.npz"
    np.savez_compressed(output, **fields)
    data.encode.write_json(output.with_suffix(".json"), dict(split=split, classes=cls, coverage=coverage,
        sources=sources(), results=report, bank=meta["bank_sha256"], queries=n, photos=len(gl), replay=replay,
        b1_error=err, columns=study.original.SINGLES[3:8], device=torch.cuda.get_device_name(),
        branch="research/patch-relation-geometry", commit=commit, npz_sha256=data.encode.sha(output),
        matching_error=error, energy=[float(x.square().mean()) for x in (amount[:n], amount[n:])],
        primary="quotient", transfer_rule="Both Sketchy mAPs at least 75 and mean mAP higher than the original local score and the permuted layout control.",
        evaluator_check="64 rows per 4096 plus first 64, batched TorchMetrics equivalent for all."))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
