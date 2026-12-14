"""Is single-sketch discrimination carried by spatial relations, norm effects, or a grid prior?"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.patch_relation_geometry import capture
from experiments.paired_domain_geometry import study as original
from tf_sbir import ranking_anova


data = original.data
CACHE = original.CACHE


def sources():
    return {**capture.sources(), **original.capture.common.sources(Path(__file__), Path(ranking_anova.__file__))}


def load(paths, split):
    first = data.evaluate.read(CACHE/"seen/ready.json")["through_chunk"]
    end = data.evaluate.read(CACHE/split/"ready.json")["through_chunk"]
    positions = {p: i for i, p in enumerate(paths)}
    assert len(paths) == len(positions)
    used = set()
    out = {}
    code = capture.sources()
    for j in range(first, end):
        names = data.evaluate.read(CACHE/f"chunk-{j:04}.json")
        match = [(k, positions[p]) for k, p in enumerate(names) if p in positions]
        if not match:
            continue
        pack = torch.load(capture.DEST/f"{j:04}.pt", weights_only=True, mmap=True)
        assert pack["signature"] == (data.encode.rows_digest(names), code)
        src, dst = map(list, zip(*match))
        assert used.isdisjoint(dst)
        used.update(dst)
        for name, mat in pack["fields"].items():
            if name not in out:
                out[name] = mat.new_empty((len(paths), mat.shape[1]), device="cuda")
            out[name][dst] = mat[src].cuda()
    assert len(used) == len(paths)
    return out


def compare(score, ref, src, labels):
    n = len(src)
    a, b = score[:, src], ref[:, src]
    sums = []
    # A different source of the same class is the competitor. The query
    # is fixed. The reference and tested scores each use a single sketch.
    for i in range(0, n, 512):
        sl = slice(i, i+512)
        v = original.model.win(a.diagonal()[sl, None]-a[sl])
        t = original.model.win(b.diagonal()[sl, None]-b[sl])
        same = (src[sl, None] != src[None]) & (labels[sl, None] == labels[None])
        sums.append(torch.stack([((1-t)*v*same).sum(1), (t*(1-v)*same).sum(1),
                                 (t*same).sum(1), same.sum(1)], 1))
    return torch.cat(sums)


@torch.inference_mode()
def run(split, commit):
    data.setup()
    q, g, ql, gl, paths, cls, coverage = data.evaluate.load_split(CACHE, split)
    src = original.match(paths, ql, gl)
    features = load(paths["sketch"]+paths["photo"], split)
    ref, bank = original.capture.capture.reference()
    memory = original.NounMatch(data.ROOT / "baselines/text601_k8_sum", ref)
    text = data.base.historical()(memory.b1, q["native"], 601, 30.)
    prior = text @ g["native"].T
    n = len(ql)
    results = {}
    labels = ql.cuda()
    fields = dict(class_id=ql.numpy(), source_id=src.cpu().numpy(), query_index=np.arange(n))
    for name, x in features.items():
        left, right = x[:n], x[n:]
        report, singles, pairs, counts = original.evaluate(left, right, src, labels, gl.cuda())
        energy = ranking_anova.energies(left, right, labels, src, {})
        shares = {k: float(v.sum()/energy["total"].sum()) for k, v in energy.items()}
        score = left @ right.T
        flips = compare(score, prior, src, labels)
        size = torch.zeros((len(cls), 2), dtype=torch.double, device="cuda")
        size.index_add_(0, labels, counts.double())
        num = torch.zeros((len(cls), 2, pairs.shape[2]), dtype=torch.double, device="cuda")
        num.index_add_(0, labels, pairs*counts[..., None])
        hit = int((singles[:, 5] == 1).sum())
        resc, loss, prev, eligible = flips.double().sum(0).tolist()
        results[name] = dict(report=report, shares=shares, top10=hit, rescues=resc/eligible, losses=loss/eligible,
                             b1=prev/eligible)
        by_class = torch.zeros((len(cls), 4), dtype=torch.double, device="cuda")
        by_class.index_add_(0, labels, flips.double())
        fields[name+"_flips"] = by_class.cpu().numpy()
        fields[name+"_pairs"] = (num/size[:, :, None]).cpu().numpy()
        fields[name+"_single"] = singles.cpu().numpy()
        fields["counts"] = size.cpu().numpy()
        print(name, hit, *[round(x, 4) for x in (report["single"]["own_win"],
              report["single"]["category_top1"], report["within"]["contrast_win"],
              report["within"]["same_choice"], shares["common"], shares["source"])], flush=True)
        del score
    path = data.OUT / f"structure-{split}.npz"
    np.savez_compressed(path, **fields)
    data.encode.write_json(path.with_suffix(".json"), dict(split=split, classes=cls, coverage=coverage,
        sources=sources(), results=results, bank=bank, queries=n, photos=len(gl), block=capture.BLOCK,
        device=torch.cuda.get_device_name(), branch="research/patch-relation-geometry", commit=commit,
        label_diagnostic=True, singles=original.SINGLES, pair_columns=original.model.COLUMNS,
        npz_sha256=data.encode.sha(path)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=data.SPLITS)
    parser.add_argument("commit")
    args = parser.parse_args()
    run(args.split, args.commit)
