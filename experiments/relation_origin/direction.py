"""Can a sketch input pattern replace its deep geometry, and does the reverse operation work?"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.relation_origin import study
from experiments.patch_relation_geometry import cross

data = study.data
PRIMARY = "photo_residual"


def sources():
    return {**study.sources(), **cross.sources(), **study.previous.original.capture.common.sources(Path(__file__))}


def arms(features, n):
    deep, early = features["layer08"], features["share"]
    left, right = deep[:n], deep[n:]
    _, residual = study.model.partial(deep, early)
    residual = F.normalize(residual, dim=1)
    yield "base", None, None
    yield "deep", left, right
    yield "both_input", early[:n], early[n:]
    yield "sketch_input", early[:n], right
    yield "photo_input", left, early[n:]
    yield PRIMARY, left, residual[n:]
    yield "sketch_residual", residual[:n], right
    yield "both_residual", residual[:n], residual[n:]


def assay(q, g, cov, src, ql, gl, split, left, right):
    labels, gallery = ql.cuda(), gl.cuda()
    measures, pure = [], []
    for i in range(0, len(ql), 64):
        sl = slice(i, i+64)
        base = cross.similarities(q, g, cov, sl)["local"]
        if left is None:
            mat = base
        else:
            agreement = left[sl] @ right.T
            pure.append(study.rows(agreement, src[sl], labels[sl], gallery))
            mat = base*(agreement-1.).exp()
        assert torch.isfinite(mat).all() and mat.abs().max() <= 1+1e-6
        scores = data.metric(mat, ql[sl], gl, split, canonical=(i%4096 == 0))
        diag = study.rows(mat, src[sl], labels[sl], gallery).cpu()
        measures.append(torch.cat([scores,diag], 1))
    return torch.cat(measures).numpy(), torch.cat(pure).cpu().numpy() if pure else None


def summarize(measures):
    return dict(means=measures.mean(0, dtype=float).tolist(), full=int((measures[:,-2]<11).sum()),
                within=int((measures[:,-3]<11).sum()), top1=int((measures[:,-2]==1).sum()))


@torch.inference_mode()
def run(split, commit):
    data.setup()
    f = data.OUT/f"origins-{split}.json"
    assert data.evaluate.read(f)["sources"] == study.sources()
    q, g, cov, src, ql, gl, paths, classes, coverage, idx, meta, err, replay = cross.inputs(split)
    features = study.load(paths["sketch"]+paths["photo"], split, ("share","layer08"))
    n = len(ql)
    arrays = {"class_id": ql.numpy(), "source_id": src.cpu().numpy(), "query_index": idx}
    results, diagnostics = {}, {}
    for name, left, right in arms(features, n):
        measures, pure = assay(q,g,cov,src,ql,gl,split,left,right)
        arrays[name] = measures
        results[name] = summarize(measures)
        if pure is not None:
            arrays[name+"_only"] = pure
            diagnostics[name] = summarize(pure)
        print(name, "metrics", 100*np.array(results[name]["means"][:2]), "full", results[name]["full"],
              "within", results[name]["within"], "alone", diagnostics.get(name,{}).get("full"), flush=True)
    file = data.OUT/f"direction-{split}.npz"
    np.savez_compressed(file, **arrays)
    data.encode.write_json(file.with_suffix(".json"), dict(split=split, classes=classes, coverage=coverage,
        sources=sources(), results=results, bank=meta["bank_sha256"], queries=n, photos=len(gl), replay=replay,
        b1_error=err, columns=("AP","P",*study.SINGLES), primary=PRIMARY, diagnostics=diagnostics,
        device=torch.cuda.get_device_name(), branch=study.capture.BRANCH, commit=commit, seed=42,
        reference=data.encode.sha(f), npz_sha256=data.encode.sha(file),
        rule="Require both mAPs >= 75, higher two-split mean mAP than the fixed local score and its reverse, and source recall improvement in both splits before TU.",
        protocol="Official batched metric with reference validation every 4096 queries, all original rows."))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
