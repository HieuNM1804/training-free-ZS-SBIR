"""Can a sparse rank-based structural term spare the non-source order?"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.structural_rank_evidence import study
from tf_sbir import source_rank_intervention as attribution


data = study.data
reference = study.reference
PRIMARY = "bank"


def sources():
    return {**study.sources(), **study.study.original.capture.common.sources(
        Path(__file__), Path(attribution.__file__))}


def pilot():
    files = [data.OUT / f"pilot-{s}.json" for s in data.SPLITS]
    hist = [data.evaluate.read(f) for f in files]
    assert all(h["sources"] == study.sources() for h in hist)
    # Check that the rare-event control has an instance benefit without the large
    # observed AP tradeoff of the conditional proposal. The pilot is exploratory.
    levels = {}
    for k in hist[0]["results"]:
        levels[k] = np.mean([h["results"][k]["metrics"] for h in hist], axis=0).tolist()
    assert all(h["results"][PRIMARY]["all10"] > h["results"]["local"]["all10"] for h in hist)
    assert max((k for k in levels if k != "local"), key=lambda k: tuple(levels[k])) == PRIMARY
    return dict(levels=levels, pilot=[data.encode.sha(f) for f in files], primary=PRIMARY)


@torch.inference_mode()
def run(split, commit):
    data.setup()
    decision = pilot()
    q, g, cov, src, ql, gl, paths, cls, coverage, idx, meta, err, replay = study.cross.inputs(split)
    x = study.study.load(paths["sketch"]+paths["photo"], split)
    n = len(ql)
    ref, refs = reference.load()
    N = refs["rows"]
    weight = study.diagnose.model.log_evidence(N,N).exp().float().cuda()
    # Compare the same rule against scrambled spatial coding and CKA.
    keys = {"bank": "joint", "null_grid": "null", "cka": "cka"}
    cutoff = len(gl) if split == "sketchy_1" else 200
    qgpu, ggpu = ql.cuda(), gl.cuda()
    fields = dict(class_id=ql.numpy(), source_id=src.cpu().numpy(), query_index=idx)
    extra = []
    for i in range(0, n, 64):
        sl = slice(i, min(n, i+64))
        baseline = study.cross.similarities(q, g, cov, sl)["local"]
        for name, role in keys.items():
            ranks = study.diagnose.model.rank(x[role][:n][sl], x[role][n:], ref[role])
            assert ranks.shape == baseline.shape
            updated = baseline*weight[ranks]
            row = study.measures(updated, src[sl], ql[sl], gl, qgpu[sl], ggpu, split, i%4096 == 0)
            fields.setdefault(name, np.empty((n, 5), dtype=np.float32))[sl] = row
            if name == PRIMARY:
                contrast = attribution.contrasts(baseline.cpu(), updated.cpu(), src[sl].cpu(), ql[sl], gl, cutoff)
                np.testing.assert_allclose(contrast[:, 3].numpy(), row[:, 0], rtol=0., atol=1e-6)
                extra.append(contrast.numpy())
        if i%2048 == 0:
            print(split, i, flush=True)
    arms = np.concatenate(extra)
    fields["arms"] = arms
    a, b, c, d = 100*arms.mean(0, dtype=float)
    report = dict(original=a, after=d, source=.5*(b-a+d-c), rest=.5*(c-a+d-b))
    summary = {}
    for name in keys:
        mat = fields[name]
        summary[name] = dict(metrics=(100*mat[:, :2].mean(0, dtype=float)).tolist(),
            misses=int((mat[:, 1]==0).sum()), within10=int((mat[:, 2]<11).sum()), all10=int((mat[:, 3]<11).sum()),
            all1=int((mat[:, 3]==1).sum()), top1=float(100*mat[:, 4].mean(dtype=float)))
    path = data.OUT/f"sparse-{split}.npz"
    np.savez_compressed(path, **fields)
    data.encode.write_json(path.with_suffix(".json"), dict(split=split, decision=decision, sources=sources(),
        reference=data.encode.sha(data.OUT/"reference.json"), commit=commit, branch="research/structural-rank-evidence",
        bank=meta["bank_sha256"], queries=n, photos=len(gl), coverage=coverage, b1_error=err, replay=replay,
        classes=cls, results=summary, rank_attribution=report, primary=PRIMARY, label_diagnostic="arms",
        device=torch.cuda.get_device_name(), columns=["AP","precision","within_rank","all_rank","top1"],
        npz_sha256=data.encode.sha(path)))
    print(summary, report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
