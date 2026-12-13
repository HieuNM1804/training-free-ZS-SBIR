"""Exact single-arm hit rates under class-conditional random assignment."""

import argparse
from pathlib import Path

from numba import njit
import numpy as np
import torch

from experiments.layernorm_fiber import common, routes
from experiments.local_lexical_agreement import full, study
from experiments.photo_error_coupling import study as original
from tf_sbir import lexical_assignment_distribution as law
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch


data = common.data
frequencies = njit(law.probabilities)


@njit
def calculate(rows, labels, sizes, cutoff):
    # Truncated convolution gives the exact first K coefficients. Lost mass
    # cannot return because false counts are nonnegative.
    results = np.zeros((len(rows), cutoff), dtype=np.float64)
    for q in range(len(rows)):
        p = np.zeros(cutoff, dtype=np.float64)
        p[0] = 1.
        idx = 0
        for j in range(len(sizes)):
            n = sizes[j]
            c = rows[q, idx:idx+n]
            idx += n
            if labels[q] == j:
                continue
            if np.max(c) == 0:
                continue
            a = frequencies(c, cutoff)
            z = np.zeros(cutoff, dtype=np.float64)
            for k in range(cutoff):
                if p[k] > 0:
                    for t in range(cutoff - k):
                        z[k+t] += p[k] * a[t]
            p = z
            if p.sum() == 0:
                break
        results[q] = p
    return results


def counts_above(a, w, threshold):
    n = w.size(1)
    s = w.sort(1).values
    t = threshold / torch.where(a == 0, torch.ones_like(a), a)
    hi = n - torch.searchsorted(s, t, right=True)
    lo = torch.searchsorted(s, t)
    return torch.where(a > 0, hi, torch.where(a < 0, lo, n * (threshold < 0).long()))


def probabilities(geo, word, labels, gl, groups, sizes, k):
    coef, weights = geo.double(), word.double()
    scores = coef * weights
    truth = labels[:, None] == gl[None]
    best = scores.masked_fill(~truth, -torch.inf).max(1, keepdim=True).values
    # A tie with the K-th false score counts as a success throughout this diagnostic.
    kth = scores.masked_fill(truth, -torch.inf).topk(k, 1).values[:, -1:]
    counts = []
    labels_cpu = labels.cpu().numpy()
    expected = np.zeros(len(labels_cpu))
    positive = np.zeros(len(labels_cpu))
    for j, ids in enumerate(groups):
        a, w = coef[:, ids], weights[:, ids]
        counts.append(counts_above(a, w, best))
        same = np.flatnonzero(labels_cpu == j)
        if len(same):
            # When permuting only the true class, a miss requires every assigned
            # product to be strictly below the unchanged K-th negative score.
            below = counts_above(-a[same], w[same], -kth[same]).cpu().numpy()
            positive[same] = 1. - law.all_eligible(below)
    hist = torch.cat(counts, dim=1).cpu().numpy()
    offset = 0
    for j, n in enumerate(sizes):
        expected += hist[:, offset:offset+n].mean(1) * (labels_cpu != j)
        offset += n
    negative = calculate(hist, labels_cpu, sizes, k).sum(1)
    return negative, positive, expected, best[:, 0].cpu().numpy()


@torch.inference_mode()
def run(split):
    data.setup()
    previous = data.OUT / f"coupling-{split}.json"
    reference = data.evaluate.read(previous)
    assert reference["sources"] == original.sources() and reference["npz_sha256"] == data.encode.sha(previous.with_suffix(".npz"))
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "full")
    reader = common.capture.reader()
    fiber = Fiber(reader)
    memory = NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    a, _ = routes.tables(fiber, memory, q, memory.draw, "source", "exchange")
    target, _ = routes.tables(fiber, memory, g, memory.photo, "target", "exchange")
    probs, _ = study.pool(q, paths["sketch"], reader, fiber, memory)
    text = data.base.historical()(memory.b1, q["u"], 601, 30.)
    k = reference["k"]
    groups = [torch.where(gl == c)[0].cuda() for c in range(len(cls))]
    numbers = np.array([len(v) for v in groups])
    gl = gl.cuda()
    fields, results = {}, {}
    with np.load(previous.with_suffix(".npz")) as history:
        np.testing.assert_array_equal(ql.numpy(), history["class_id"])
        hist = {"plain": [], "local": []}
        for i in range(0, len(ql), 128):
            sl = slice(i, i+128)
            _, vis, _, like = common.similarities(q, g, cov, sl)
            geom = ((a["t"][sl] @ target["h"].T + vis) / 2) * like
            mats = {"plain": (text[sl] @ g["u"].T, q["p"][sl] @ g["p"].T),
                    "local": (geom, probs[full.PRIMARY][sl] @ target["lex"].T)}
            for tag, (visual, word) in mats.items():
                values = probabilities(visual, word, ql[sl].cuda(), gl, groups, numbers, k)
                hist[tag].append(np.column_stack(values))
            if i % 2048 == 0:
                print(split, i, flush=True)
        for tag in hist:
            fields[tag] = np.concatenate(hist[tag])
            neg, pos, mean, best = fields[tag].T
            prior = history[tag]
            np.testing.assert_allclose(mean, prior[:, 1], rtol=0., atol=1e-8)
            np.testing.assert_array_equal(best, prior[:, 4])
            failed = prior[:, 0] >= k
            results[tag] = {}
            for name, hit in (("negative", neg), ("positive", pos)):
                assert hit.min() >= 0 and hit.max() <= 1 + 1e-10
                results[tag][name] = dict(recovered=float(hit[failed].sum()),
                    introduced=float((1 - hit[~failed]).sum()), misses=float((1 - hit).sum()),
                    recover_95=int((hit[failed] >= .95).sum()))
            print(tag, results[tag], flush=True)
    path = data.OUT / f"law-{split}.npz"
    np.savez_compressed(path, **fields, class_id=ql.numpy(), query_index=idx)
    data.encode.write_json(path.with_suffix(".json"), dict(split=split, sources={**original.sources(),
         **common.sources(Path(__file__), Path(law.__file__))}, reference=data.encode.sha(previous), k=k,
         coverage=coverage, results=results, bank=meta["bank_sha256"], npz_sha256=data.encode.sha(path),
         columns=["negative_hit", "positive_hit", "negative_mean", "best_positive"], label_diagnostic=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    run(p.parse_args().split)
