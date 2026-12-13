"""Run the reference elementwise cosine loop as well as the normalized dot-product audit."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.layernorm_fiber import common, confirm
from experiments.local_lexical_agreement import comparison, full
from tf_sbir import metrics
from tf_sbir.text_visual_fusion import TextQuery


data = common.data


@torch.inference_mode()
def run(split):
    data.setup()
    prev = data.OUT / f"comparison-{split}.json"
    rec = data.evaluate.read(prev)
    assert rec["sources"] == comparison.sources()
    assert rec["npz_sha256"] == data.encode.sha(prev.with_suffix(".npz"))
    q, g, ql, gl, paths, cls, coverage = data.evaluate.load_split(data.base.CACHE, split)
    assert coverage == rec["coverage"] and (len(ql), len(gl)) == confirm.COUNTS[split]
    text = TextQuery(data.ROOT / "baselines/text601_k8_sum/constants.pt")
    query = data.base.historical()
    metric = (200, 200) if split == "sketchy_2" else (0, 100)
    results, summary = {}, {}
    with np.load(prev.with_suffix(".npz")) as archive:
        np.testing.assert_array_equal(archive["class_id"], ql.numpy())
        for k in (8, 601):
            key = f"B1-{k}"
            embeddings = query(text, q["native"], k, 30.)
            rows = metrics.cosine_rows(embeddings, g["native"], batch_size=1)
            values = list(metrics.metric_batches(zip(rows, ql, strict=True), gl, *metric, workers=1))
            a = torch.cat(values).numpy()
            assert a.shape == (len(ql), 2) and np.isfinite(a).all()
            results[key] = a
            diff = a.astype(float) - archive[key]
            summary[key] = dict(scores=(100 * a.mean(0, dtype=float)).tolist(),
                            score_delta_pp=(100 * diff.mean(0)).tolist(),
                            changed_queries=(diff != 0).sum(0).tolist(),
                            max_change=np.abs(diff).max(0).tolist(),
                            paired_ci=data.base.ci(archive[full.PRIMARY][:, 0], a[:, 0], ql.numpy()))
            print(split, key, summary[key], flush=True)
    path = data.OUT / f"strict-{split}.npz"
    np.savez_compressed(path, **results, query_index=np.arange(len(ql)), class_id=ql.numpy())
    data.encode.write_json(path.with_suffix(".json"), dict(split=split, reference=data.encode.sha(prev),
        sources={**comparison.sources(), **common.sources(Path(__file__))}, npz_sha256=data.encode.sha(path),
        coverage=coverage, seed=42, results=summary, metric=metric, device=torch.cuda.get_device_name()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=tuple(confirm.COUNTS))
    run(p.parse_args().split)
