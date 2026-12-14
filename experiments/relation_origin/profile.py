"""Test when the two directions diverge, holding either image at its input map."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.relation_origin import study

data = study.data
BASE = ("energy", "share", "layer00", "pc1", "tail", "angular", "radius")
DEPTH = tuple(f"layer{i:02}" for i in range(13))


def directions():
    for name in DEPTH:
        yield "drawing_"+name, "share", name
        yield "photo_"+name, name, "share"
    for name in BASE:
        yield "drawing8_"+name, name, "layer08"
        yield "photo8_"+name, "layer08", name


def sources():
    return {**study.sources(), **study.previous.original.capture.common.sources(Path(__file__))}


@torch.inference_mode()
def run(split, commit):
    data.setup()
    path = data.OUT/f"origins-{split}.json"
    assert data.evaluate.read(path)["sources"] == study.sources()
    _, _, ql, gl, paths, classes, coverage = data.evaluate.load_split(study.CACHE, split)
    src = study.previous.original.match(paths, ql, gl)
    features = study.load(paths["sketch"]+paths["photo"], split, set(BASE+DEPTH))
    n = len(ql)
    labels, gallery = ql.cuda(), gl.cuda()
    arrays = {"class_id": ql.numpy(), "query_index": np.arange(n), "source_id": src.cpu().numpy()}
    counts = torch.bincount(labels)
    results = {}
    for tag, a, b in directions():
        x, y = features[a][:n], features[b][n:]
        values = torch.cat([study.rows(x[i:i+256] @ y.T, src[i:i+256], labels[i:i+256], gallery)
                            for i in range(0,n,256)])
        ex, same, other, win, within, full, top = values.T
        # Store exact ranks per row and additive diagnostics summed per class.
        more = torch.stack([ex-same, same-other, win, within, full, top,
                            (within<11).float(), (full<11).float(), (full==1).float()], 1)
        sums = more.new_zeros(len(classes), more.size(1), dtype=torch.double)
        sums.index_add_(0, labels, more.double())
        arrays[tag+"_sums"] = sums.cpu().numpy()
        arrays[tag+"_ranks"] = values[:,4:6].cpu().numpy()
        results[tag] = dict(sketch=a, photo=b, means=study.avg(more), hits=int((full<11).sum()))
        print(tag, results[tag]["hits"], *np.round(results[tag]["means"][:3],5), flush=True)
    file = data.OUT/f"profile-{split}.npz"
    np.savez_compressed(file, **arrays)
    data.encode.write_json(file.with_suffix(".json"), dict(split=split, classes=classes, coverage=coverage,
        sources=sources(), reference=data.encode.sha(path), results=results, queries=n, photos=len(gl),
        device=torch.cuda.get_device_name(), branch=study.capture.BRANCH, commit=commit, seed=42,
        columns=("source_margin","class_margin","win","within_rank","rank","category","within10","full10","full1"),
        counts=counts.cpu().tolist(), label_diagnostic=True, npz_sha256=data.encode.sha(file)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
