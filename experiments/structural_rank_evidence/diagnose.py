"""Is unusually strong agreement specific to the source or generic to every photo?"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.structural_rank_evidence import reference
from tf_sbir import structural_rank_evidence as model


data = reference.data
study = reference.study


def sources():
    return {**reference.sources(), **study.original.capture.common.sources(Path(__file__), Path(model.__file__))}


@torch.inference_mode()
def run(split, commit):
    data.setup()
    _, _, ql, gl, paths, cls, coverage = data.evaluate.load_split(study.CACHE, split)
    src = study.original.match(paths, ql, gl)
    ref, meta = reference.load()
    n = len(ql)
    features = study.load(paths["sketch"]+paths["photo"], split)
    arrays = dict(source_id=src.cpu().numpy(), class_id=ql.numpy(), query_index=np.arange(n))
    results = {}
    N = meta["rows"]
    for name in reference.ROLES:
        x = features[name]
        truth = ql.cuda()[:, None] == gl.cuda()[None]
        rank = torch.cat([model.rank(x[i:min(i+128,n)], x[n:], ref[name]) for i in range(0,n,128)])
        assert rank.min() >= 0 and rank.max() <= N
        target = rank.gather(1, src[:, None])
        dest = torch.zeros((len(cls), 3, N+1), device="cuda", dtype=torch.long)
        for k in range(len(cls)):
            same = ql == k
            bins = rank[same]
            label = truth[same]
            pos = target[same, 0]
            dest[k, 0] = torch.bincount(pos, minlength=N+1)
            dest[k, 1] = torch.bincount(bins[label], minlength=N+1) - dest[k, 0]
            dest[k, 2] = torch.bincount(bins[~label], minlength=N+1)
        assert dest.min() >= 0 and dest.sum() == n*len(gl)
        arrays[name] = dest.cpu().numpy()
        arrays[name+"_source"] = target[:, 0].cpu().numpy().astype(np.int16)
        counts = dest.sum(0).cpu().numpy()
        stats = counts/counts.sum(1, keepdims=True)
        # Report a fixed grid for checking the distribution, never to set an operating point.
        summary = {"first": stats[:, 0].tolist(), "percentile01": stats[:, :int(.01*(N+1))].sum(1).tolist(),
                   "total": counts.sum(1).tolist(), "median": [int(np.searchsorted(s.cumsum(), .5)) for s in stats]}
        print(name, summary, flush=True)
        results[name] = summary
        del rank, truth
    f = data.OUT/f"diagnose-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(split=split, sources=sources(),
        reference=data.encode.sha(data.OUT/"reference.json"), bank=meta["bank"], queries=n,
        photos=len(gl), classes=cls, coverage=coverage, columns=["source", "other_same", "wrong"],
        device=torch.cuda.get_device_name(), branch="research/structural-rank-evidence", commit=commit,
        results=results, label_diagnostic=True, npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
