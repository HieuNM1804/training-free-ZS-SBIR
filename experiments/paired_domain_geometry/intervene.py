"""Test direct attention and MLP contributions separately while keeping all indirect paths."""

import argparse
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.paired_domain_geometry import study, reference
from tf_sbir import centered_mlp_response


data = study.data


def sources():
    return {**reference.sources(), **study.capture.common.sources(Path(__file__), Path(centered_mlp_response.__file__))}


def setup(split):
    data.setup()
    q, g, ql, gl, paths, cls, coverage = data.evaluate.load_split(study.CACHE, split)
    src = study.match(paths, ql, gl)
    original = torch.cat([q["native"], g["native"]])
    v = study.capture.capture.reader().visual
    ref_path = data.ROOT / "reference-states.pt"
    meta = data.evaluate.read(data.OUT / "reference.json")
    assert meta["sources"] == reference.sources() and data.encode.sha(ref_path) == meta["file_sha256"]
    mem = torch.load(ref_path, weights_only=True, mmap=True)
    assert meta["bank"] == mem["bank"] == study.capture.capture.reference()[1]
    trace = study.load(split, paths["sketch"] + paths["photo"])
    x = torch.cat([reference.codes(rows, v) for rows in trace["states"].split(512)])
    del trace
    u = x.sum(1)
    error = float((u-original).abs().max())
    assert error < 6e-5
    return x, u, mem, ql, gl, src, cls, coverage, meta, error


def arms(x, u, mem, n):
    # Replacing a direct readout does not change what enters a later attention block.
    mean = mem["parts"].double().mean(0).float().cuda()
    indices = {"mlp": list(range(2, 25, 2)), "attention": list(range(1, 25, 2)),
               "last_mlp": [24], "prior_mlp": list(range(2, 23, 2))}
    yield "base", u[:n], u[n:]
    for name, selected in indices.items():
        diff = x[:, selected].sum(1) - mean[selected].sum(0)
        z = F.normalize(u - diff)
        yield "sketch_"+name, z[:n], u[n:]
        if name == "mlp":
            yield "photo_mlp", u[:n], z[n:]
            yield "both_mlp", z[:n], z[n:]
            null = centered_mlp_response.move(u[:n], z[:n], (-diff[:n]).roll(137, 1))
            assert ((u[:n]*z[:n]).sum(1)-(u[:n]*null).sum(1)).abs().max() < 1e-5
            yield "sketch_mlp_null", null, u[n:]


@torch.inference_mode()
def run(split, commit):
    x, u, mem, ql, gl, src, cls, coverage, meta, error = setup(split)
    n = len(ql)
    mk, pk = (200, 200) if split == "sketchy_2" else (0, 100)
    fields = {"class_id": ql.numpy(), "query_index": np.arange(n)}
    results = {}
    for tag, a, b in arms(x, u, mem, n):
        result, s, pairs, counts = study.evaluate(a, b, src, ql.cuda(), gl.cuda())
        # Archive per-query AP and precision, and class-level pairing summaries.
        vals, _, err = data.evaluate.rank(a, b, ql, gl, mk, pk, canonical=False)
        fields[tag] = vals.numpy()
        fields[tag+"_single"] = s.cpu().numpy()
        num = torch.zeros((len(cls), 2, pairs.shape[2]), dtype=torch.double, device="cuda")
        size = torch.zeros((len(cls), 2), dtype=torch.double, device="cuda")
        num.index_add_(0, ql.cuda(), pairs*counts[..., None])
        size.index_add_(0, ql.cuda(), counts.double())
        fields[tag+"_pairs"] = (num/size[..., None]).cpu().numpy()
        fields["pair_sizes"] = size.cpu().numpy()
        results[tag] = dict(metrics=(vals.double().mean(0)*100).tolist(), error=err, report=result)
        print(tag, results[tag]["metrics"], *(round(v, 4) for v in (result["source_mean_gap"],
              result["single"]["own_top10"], result["within"]["contrast_win"],
              result["within"]["same_choice"])), flush=True)
    path = data.OUT / f"ablation-{split}.npz"
    np.savez_compressed(path, **fields)
    data.encode.write_json(path.with_suffix(".json"), dict(split=split, classes=cls, coverage=coverage,
        reference=data.encode.sha(data.OUT / "reference.json"), results=results, sources=sources(),
        queries=n, photos=len(gl), replay=error, device=torch.cuda.get_device_name(), bank=meta["bank"],
        evaluator=version("torchmetrics"), evaluator_checks="one per batch of 64", singles=study.SINGLES,
        pair_columns=study.model.COLUMNS, branch="research/paired-domain-geometry", commit=commit,
        npz_sha256=data.encode.sha(path)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
