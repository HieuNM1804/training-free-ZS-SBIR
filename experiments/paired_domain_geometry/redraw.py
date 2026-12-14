"""Localize persistent within-class preference in the actual CLIP readout."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.paired_domain_geometry import study
from tf_sbir import redraw_components as repeat


data = study.data


@torch.inference_mode()
def run(split, commit):
    data.setup()
    previous = data.OUT / f"geometry-{split}.json"
    base = data.evaluate.read(previous)
    assert base["sources"] == study.sources() and base["npz_sha256"] == data.encode.sha(previous.with_suffix(".npz"))
    q, g, ql, gl, paths, classes, coverage = data.evaluate.load_split(study.CACHE, split)
    src = study.match(paths, ql, gl)
    v = study.capture.capture.reader().visual
    n = len(ql)
    trace = study.load(split, paths["sketch"] + paths["photo"])
    z = trace["states"]
    del trace
    layer = v.ln_post
    x = torch.cat([study.model.residual_readout(rows, layer.weight, layer.bias, v.proj, layer.eps)
                   for rows in z.split(512)])
    u = F.normalize(layer(z[:, -1]) @ v.proj)
    replay = float((u-torch.cat([q["native"], g["native"]])).abs().max())
    error = float((x.sum(1)-u).abs().max())
    assert replay < 6e-5 and error < 6e-5
    names = ["start"] + [tag + str(k).zfill(2) for k in range(1, 13)
                          for tag in ("att", "mlp")] + ["offset"]
    pieces = {name: (x[:n, j].contiguous(), x[n:, j].contiguous()) for j, name in enumerate(names)}
    del x
    r, sizes, eligible = repeat.contributions(u[:n], u[n:], src, gl.cuda(), pieces)
    fields = {name: value.cpu().numpy() for name, value in r.items()}
    weights = sizes.cpu().numpy()
    check = np.stack([fields[k] for k in names]).sum(0)
    np.testing.assert_allclose(check[..., :-1], fields["total"][..., :-1], rtol=0., atol=1e-6)
    print("matched", n, int(eligible.sum()), replay, error, flush=True)
    for tag, value in (("patch", torch.cat([q["patch"], g["patch"]])),
                       ("hidden08", F.normalize(z[:, 16] - z[:, 16].mean(1, keepdim=True))),
                       ("hidden11", F.normalize(z[:, 22] - z[:, 22].mean(1, keepdim=True))),
                       ("att12", F.normalize(z[:, 23] - z[:, 23].mean(1, keepdim=True))),
                       ("hidden12", F.normalize(z[:, 24] - z[:, 24].mean(1, keepdim=True)))):
        scores, other, _ = repeat.contributions(value[:n], value[n:], src, gl.cuda(), {})
        assert torch.equal(other, sizes)
        fields["view_"+tag] = scores["total"].cpu().numpy()
    means = {key: ((values*weights[..., None]).sum(0)/weights.sum(0)[:, None]).tolist()
             for key, values in fields.items()}
    for k in means:
        print(k, *[round(v, 4) for v in np.array(means[k][0])*1000], flush=True)
    path = data.OUT / f"repeat-{split}.npz"
    np.savez_compressed(path, **fields, sizes=weights, eligible=eligible.cpu().numpy())
    data.encode.write_json(path.with_suffix(".json"), dict(split=split, classes=classes, coverage=coverage,
        reference=data.encode.sha(previous), results=means, names=names, metrics=repeat.NAMES,
        sources={**study.sources(), **study.capture.common.sources(Path(__file__), Path(repeat.__file__))},
        rows=n, eligible=int(eligible.sum()), label_diagnostic=True, device=torch.cuda.get_device_name(),
        replay=replay, reconstruction=error, branch="research/paired-domain-geometry", commit=commit,
        npz_sha256=data.encode.sha(path)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
