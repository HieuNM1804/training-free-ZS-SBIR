"""Where can lexical erasure ever restore a lost positive? Labels enter only after ranking."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.lexical_miss_channel import study
from experiments.layernorm_fiber import common, routes
from tf_sbir import erasure_envelope as method
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch


data = common.data


def analyze(y, z, mass, truth, k):
    a, b = np.asarray(y, dtype=float), np.asarray(z, dtype=float)
    positive = a[truth].max()
    initial = int(np.sum(a[~truth] > positive))
    end = int(np.sum(b[~truth] > b[truth].max()))
    if initial >= k:
        stats = method.intervals(a, b, truth, k)
    else:
        stats = np.array([initial, end, -1, -1, -1, -1, -1], dtype=float)
    current = mass * a + (1 - mass) * b
    actual = int(np.sum(current[~truth] > current[truth].max()))
    return np.r_[stats, actual]


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "full")
    reader = common.capture.reader()
    fiber = Fiber(reader)
    memory = NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    a, _ = routes.tables(fiber, memory, q, memory.draw, "source", "exchange")
    b, _ = routes.tables(fiber, memory, g, memory.photo, "target", "exchange")
    readings, check = study.read(reader, fiber, memory, q, paths["sketch"])
    text = data.base.historical()(memory.b1, q["u"], 601, 30)
    reports = {"plain": [], "local": []}
    k = 200 if split == "sketchy_2" else 100
    norm = readings["support"].cpu().numpy().ravel()
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        _, v, _, like = common.similarities(q, g, cov, sl)
        geometry = ((a["t"][sl] @ b["h"].T + v) / 2) * like
        b1 = text[sl] @ g["u"].T
        for case, left, right, carrier in (("plain", q["p"], g["p"], b1),
                                          ("local", readings["accepted"], b["lex"], geometry)):
            start = ((left[sl] @ right.T) * carrier).cpu().numpy()
            end = carrier.cpu().numpy().astype(float) / left.shape[1]
            for j in range(len(start)):
                truth = (gl == ql[i+j]).numpy()
                reports[case].append(analyze(start[j], end[j], norm[i+j], truth, k))
        if i % 4096 == 0:
            print(split, i, flush=True)
    values = {k: np.stack(v) for k, v in reports.items()}
    dest = data.OUT / f"envelope-{split}.npz"
    np.savez_compressed(dest, **values, support=norm, class_id=ql.numpy(), query_index=idx)
    summary = {}
    for key, rows in values.items():
        failed = rows[rows[:, 0] >= k]
        can = failed[:, 2] < k
        summary[key] = dict(failed=len(failed), possible=int(can.sum()), end=int((failed[:, 1] < k).sum()),
                            restored=int((failed[:, 7] < k).sum()), final_misses=int((rows[:, 7] >= k).sum()),
                            recoverable_threshold=np.quantile(failed[can, 3], [.1, .5, .9]).tolist())
    rec = dict(split=split, bank=meta["bank_sha256"], coverage=coverage, k=k, classes=cls, seed=42,
               sources={**study.sources(), **common.sources(Path(__file__), Path(method.__file__))},
               evaluator="Unrounded lines, strict outrank, positive-width intervals. Diagnostic only.",
               columns=["initial", "end", "infimum", "first", "width", "components", "frontier", "realized"],
               npz_sha256=data.encode.sha(dest), results=summary, check=check)
    data.encode.write_json(dest.with_suffix(".json"), rec)
    print(split, summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    run(p.parse_args().split)
