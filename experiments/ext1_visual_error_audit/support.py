"""Measure disagreement of routing with observed spatial variation, without modifying either."""
import json
from pathlib import Path
import numpy as np
import torch
from experiments.ext1_visual_error_audit import capture as io


NAMES = ("flat_fraction", "flat_attention", "flat_excess", "edge_effective_support",
         "attention_effective_support", "attention_minus_edge_support", "edge_attention_tv",
         "center_gap", "spread_gap", "head_mean_tv", "mass_inside_edge_median")


def describe(data):
    a = data["attention"].double()
    m = a.mean(1)
    m /= m.sum(1, keepdims=True)
    e = data["edge"].double()
    flat = (e == 0).double()
    total = e.sum(1, keepdim=True)
    print("complete flats", int((total == 0).sum()), flush=True)
    e = torch.where(total > 0, e/total.clamp_min(1e-20), torch.full_like(e, 1/49))
    x = torch.arange(-3, 4, dtype=m.dtype)
    xy = torch.cartesian_prod(x, x)
    def spread(w):
        return (w@xy.square().sum(1) - (w@xy).square().sum(1)).clamp_min(0).sqrt()
    ne, nm = e.square().sum(1).reciprocal(), m.square().sum(1).reciprocal()
    out = torch.stack((flat.mean(1), (m*flat).sum(1), ((m-1/49)*flat).sum(1), ne, nm, nm-ne,
                       .5*(m-e).abs().sum(1), ((m-e)@xy).norm(dim=1), spread(m)-spread(e),
                       .5*(a-e[:,None]).abs().sum(2).mean(1), (m*(e>e.median(1).values[:,None])).sum(1)), 1)
    assert torch.isfinite(out).all()
    return out.numpy()


if __name__ == "__main__":
    io.setup()
    ref = json.loads((io.OUT/"zero.json").read_bytes())
    assert ref["split"] == "sketchy_1" and ref["seen"] == 0
    stats = {}
    for k, expected in ref["tensors"].items():
        path = io.META/(k+".pt")
        assert io.sha(path) == expected
        stats[k] = describe(torch.load(path, weights_only=True, map_location="cpu"))
        print(k, stats[k].mean(0))
    f = io.OUT/"support.npz"
    np.savez_compressed(f, **stats)
    info = dict(split="sketchy_1", features=NAMES, inputs=ref["tensors"], code=io.sha(Path(__file__)),
                sha256=io.sha(f))
    f.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print("ready", f.stat().st_size)
