"""Evaluate both source-rank and non-source-order counterfactuals on all original queries."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.patch_relation_geometry import cross, study
from tf_sbir import source_rank_intervention as method


data = study.data


@torch.inference_mode()
def run(split, commit):
    data.setup()
    path = data.OUT / f"cross-{split}.json"
    earlier = data.evaluate.read(path)
    assert earlier["sources"] == cross.sources() and data.encode.sha(path.with_suffix(".npz")) == earlier["npz_sha256"]
    q, g, cov, src, ql, gl, paths, cls, coverage, idx, meta, err, replay = cross.inputs(split)
    joint = study.load(paths["sketch"]+paths["photo"], split)["joint"]
    ids = src.cpu()
    k = 200 if split == "sketchy_2" else len(gl)
    values = []
    for i in range(0, len(ql), 128):
        sl = slice(i, i+128)
        base = cross.similarities(q, g, cov, sl)["local"]
        changed = base * cross.score_pair(joint, len(ql), sl)
        values.append(method.contrasts(base.cpu(), changed.cpu(), ids[sl], ql[sl], gl, k))
        if i % 4096 == 0:
            print(split, i, flush=True)
    vals = torch.cat(values).numpy()
    with np.load(path.with_suffix(".npz")) as old:
        for case, col in (("local_original", 0), ("local_joint", 3)):
            np.testing.assert_allclose(vals[:, col], old[case][:, 0], atol=1e-6, rtol=0.)
    output = data.OUT / f"attribution-{split}.npz"
    np.savez_compressed(output, ap=vals, query_index=idx, class_id=ql.numpy(), source_id=ids.numpy())
    a, b, c, d = 100*vals.mean(0, dtype=float)
    result = dict(arms=[a, b, c, d], source=.5*((b-a)+(d-c)), rest=.5*((c-a)+(d-b)))
    data.encode.write_json(output.with_suffix(".json"), dict(split=split, classes=cls, coverage=coverage, k=k,
        sources={**cross.sources(), **study.original.capture.common.sources(Path(__file__), Path(method.__file__))},
        results=result, bank=meta["bank_sha256"], queries=len(ql), photos=len(gl),
        branch="research/patch-relation-geometry", commit=commit, npz_sha256=data.encode.sha(output),
        reference=data.encode.sha(path), device=torch.cuda.get_device_name(), label_diagnostic=True))
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
