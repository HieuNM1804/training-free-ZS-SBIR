"""Independently replay every query of the incoming-photo likelihood and its original control."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.depiction_cross_moments import gaussian, study
from experiments.query_cue_dependence import study as base
from experiments.text_visual_fusion import encode, evaluate
from tf_sbir.metrics import evaluate_batch


@torch.inference_mode()
def verify(split):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    f = study.OUT / f"density-full-{split}.npz"
    record = evaluate.read(f.with_suffix(".json"))
    assert record["sources"] == gaussian.sources() and record["npz_sha256"] == encode.sha(f)
    scale = record["choices"]["joint"]
    key = scale + "/joint/with_base"
    q, g, ql, gl, paths, _, coverage, idx, meta, _ = base.prepare(split, "full", 601, 10)
    assert coverage == record["coverage"] and meta["bank_sha256"] == record["bank"]
    through = evaluate.read(base.CACHE / split / "ready.json")["through_chunk"]
    words = study.spatial_gate(paths["sketch"], through)
    reps = gaussian.archive(paths["sketch"] + paths["photo"], split, scale, False, meta["bank_sha256"])
    covariance, inverse, determinant = reps["joint"]
    nq = len(ql)
    mk, pk = (200, 200) if split == "sketchy_2" else (0, 100)
    replay = {"base": [], key: []}
    for i in range(0, nq, 64):
        sl = slice(i, min(i + 64, nq))
        original = (words[sl] @ g["p"].T) * ((q["b1_dual"][sl] @ g["h"].T + q["v"][sl] @ g["v"].T) / 2)
        kl = gaussian.divergence(inverse[sl], determinant[sl], covariance[nq:], determinant[nq:])
        for name, score in (("base", original), (key, original * (-kl).exp())):
            replay[name].append(evaluate_batch(list(zip(score.cpu(), ql[sl], strict=True)), gl, mk, pk))
    errors, values = {}, {}
    with np.load(f, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["query_index"], idx)
        for name, v in replay.items():
            a = torch.cat(v).numpy()
            errors[name] = float(np.abs(a - saved[name]).max())
            assert errors[name] < 1e-6, (name, errors[name])
            values[name] = (a.mean(0, dtype=np.float64) * 100).tolist()
    report = {"split": split, "queries": nq, "photos": len(gl), "canonical_scores": values, "max_abs_per_query_error": errors,
              "hardware": torch.cuda.get_device_name(), "seed": 42, "original_full_result": encode.sha(f.with_suffix(".json")),
              "sources": {**gaussian.sources(), Path(__file__).relative_to(study.ROOT).as_posix(): encode.sha(Path(__file__))}}
    encode.write_json(study.OUT / f"canonical-density-{split}.json", report)
    print(report["canonical_scores"], errors, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=study.SPLITS, required=True)
    verify(parser.parse_args().split)
