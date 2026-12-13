"""Replay the historical B1 and a simple word-agreement control under identical evaluation."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.layernorm_fiber import common, confirm
from experiments.local_lexical_agreement import full
from tf_sbir.text_visual_fusion import TextQuery


data = common.data


def sources():
    return {**full.sources(), **common.sources(Path(__file__), data.ROOT / "experiments/text_visual_fusion/protocol.py")}


@torch.inference_mode()
def run(split):
    data.setup()
    saved = data.OUT / f"local-full-{split}.json"
    prior = data.evaluate.read(saved)
    assert prior["sources"] == full.sources()
    assert data.encode.sha(saved.with_suffix(".npz")) == prior["npz_sha256"]
    q, g, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
    assert coverage == prior["coverage"] and (len(ql), len(gl)) == confirm.COUNTS[split]
    assert classes == prior["classes"]
    model = TextQuery(data.ROOT / "baselines/text601_k8_sum/constants.pt")
    historical = data.base.historical()
    native, photos = q["native"], g["native"]
    standard = historical(model, native, 8, 30)
    strong = historical(model, native, 601, 30)
    words = data.word_banks()
    query = (100 * (native @ words["source"].T)).softmax(1)
    targets = (100 * (photos @ words["target"].T)).softmax(1)
    metric = (200, 200) if split == "sketchy_2" else (0, 100)
    hist = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        original = standard[sl] @ photos.T
        text = strong[sl] @ photos.T
        mass = query[sl] @ targets.T
        scores = {"B1-8": original, "B1-601": text, "raw-word": mass, "raw-word-times-B1": mass * text}
        for name, score in scores.items():
            hist[name].append(data.evaluate.evaluate_batch(list(zip(score.cpu(), ql[sl], strict=True)), gl, *metric))
        if i % 4096 == 0:
            print(split, i, flush=True)
    with np.load(saved.with_suffix(".npz")) as archive:
        np.testing.assert_array_equal(archive["class_id"], ql.numpy())
        np.testing.assert_array_equal(archive["query_index"], np.arange(len(ql)))
        for k in (full.PRIMARY, "control"):
            hist[k].append(torch.from_numpy(archive[k]))
    arrays = {k: torch.cat(v).numpy() for k, v in hist.items()}
    paired = {k: data.base.ci(arrays[full.PRIMARY][:, 0], v[:, 0], ql.numpy())
              for k, v in arrays.items() if k != full.PRIMARY}
    file = data.OUT / f"comparison-{split}.npz"
    np.savez_compressed(file, **arrays, query_index=np.arange(len(ql)), class_id=ql.numpy())
    results = {k: (100 * v.mean(0, dtype=float)).tolist() for k, v in arrays.items()}
    data.encode.write_json(file.with_suffix(".json"), dict(split=split, sources=sources(), coverage=coverage,
        classes=classes, queries=len(ql), photos=len(gl), seed=42, phase="full", scores=results, paired_ci=paired,
        reference=data.encode.sha(saved), npz_sha256=data.encode.sha(file), device=torch.cuda.get_device_name(),
        anchors_used_by_baselines=False, canonical=list(arrays), k=[8, 601], beta=30,
        b1_choice="Best historical full two-Sketchy mean (tuning.csv), not chosen on TU."))
    print(split, results, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=tuple(confirm.COUNTS))
    run(p.parse_args().split)
