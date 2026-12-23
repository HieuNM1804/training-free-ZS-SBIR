"""Compare two independent device runs of the post-attention coefficients."""

import hashlib
import json
import sys
from pathlib import Path

import torch

from experiments.ext1_visual_error_audit import capture as io


def run(role):
    torch.set_num_threads(1)
    assert role in ("sketch", "photo")
    files = [io.META / (stem + role + ".pt") for stem in ("mass-", "mass-replay-")]
    m = [json.loads(p.with_suffix(".json").read_bytes()) for p in files]
    for log, p in zip(m, files, strict=True):
        assert log["sha256"] == io.sha(p) and log["role"] == role
    assert all(m[0][k] == m[1][k] for k in m[0] if k not in ("source", "sha256"))
    a, b = [
        torch.load(f, map_location="cpu", mmap=True, weights_only=True) for f in files
    ]
    assert a.keys() == b.keys()
    vectors = {}
    for k in a:
        assert torch.equal(a[k], b[k]) and a[k].shape == (m[0]["n"], 512)
        vectors[k] = hashlib.sha256(a[k].numpy().tobytes()).hexdigest()
    f = io.OUT / ("mass-check-" + role + ".json")
    report = {"inputs": m, "exact": vectors, "source": io.sha(Path(__file__))}
    f.write_text(json.dumps(report, indent=2))
    print(role, "exact", list(vectors), m[0]["n"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
