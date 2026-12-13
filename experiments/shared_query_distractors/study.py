"""Paired gallery and metric contrast with identical query vectors and positive images."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.layernorm_fiber import common, routes
from experiments.local_lexical_agreement import full, study
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch


data = common.data


def sources():
    return {**full.sources(), **common.sources(Path(__file__))}


def ranks(scores, ql, gl):
    # Extra readouts on unmodified scores, with both official cutoffs. The class
    # decomposition counts strict positive-negative inversions plus half ties.
    rows = scores.cpu()
    x = ((rows + 1.) * .5).clamp(min=torch.finfo(rows.dtype).eps, max=1.)
    complete = data.evaluate.evaluate_batch(list(zip(rows, ql, strict=True)), gl, 0, 100)
    head = data.evaluate.evaluate_batch(list(zip(rows, ql, strict=True)), gl, 200, 200)
    top = x.topk(200, dim=1, sorted=True).indices
    target = gl[top].eq(ql[:, None])
    num = ((target.cumsum(1) / torch.arange(1, 201).float()) * target).sum(1)
    num_pos = torch.bincount(gl)[ql]
    common_den = num / num_pos.clamp_max(200)
    torch.testing.assert_close(head[:, 0], num / target.sum(1).clamp_min(1), atol=1e-6, rtol=0)
    hist = torch.zeros(len(rows), int(gl.max()) + 1)
    hist.scatter_add_(1, gl[top], (~target).float())
    # Count errors for every negative class, for every positive, without sampling.
    inv = torch.zeros_like(hist)
    for label in ql.unique():
        ids = (ql == label).nonzero().flatten()
        batch = x[ids]
        pos = batch[:, gl == label].sort(dim=1).values
        worse = torch.searchsorted(pos, batch)
        better = torch.searchsorted(pos, batch, right=True)
        collisions = (.5 * (worse + better).float()) / pos.shape[1]
        collisions[:, gl == label] = 0.
        byclass = torch.zeros(len(ids), hist.shape[1])
        byclass.scatter_add_(1, gl.expand(len(ids), -1), collisions)
        inv[ids] = byclass / torch.bincount(gl).clamp_min(1)
    risk = inv.sum(1) / (inv.shape[1] - 1)
    values = torch.cat((complete, head, common_den[:, None], risk[:, None], (target.sum(1) == 0).float()[:, None]), 1)
    return values, inv, hist


@torch.inference_mode()
def run():
    data.setup()
    fiber = Fiber(common.capture.reader())
    memory = NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    slots = {}
    for split in data.SPLITS:
        q, g, ql, gl, paths, classes, cov, _, meta, err, geometry = common.prepare(split, "full")
        slots[split] = (q, g, ql, gl, paths, classes, cov, geometry)
    one, two = [slots[s] for s in data.SPLITS]
    names = sorted(set(one[4]["sketch"]) & set(two[4]["sketch"]))
    shared = sorted(set(one[5]) & set(two[5]))
    assert names and all(p.split("/")[2] in shared for p in names)
    assert sorted(p for p in one[4]["photo"] if p.split("/")[2] in shared) == sorted(
                  p for p in two[4]["photo"] if p.split("/")[2] in shared)
    def querypos(x):
        ids = {p: i for i, p in enumerate(x[4]["sketch"])}
        return np.array([ids[p] for p in names])
    j1, j2 = querypos(one), querypos(two)
    assert all(torch.equal(one[0][k][j1], two[0][k][j2]) for k in ("u", "v", "c", "m", "mix"))
    q = {k: x[j1] for k, x in one[0].items()}
    a, _ = routes.tables(fiber, memory, q, memory.draw, "source", "exchange")
    probs, _ = study.pool(q, names, common.capture.reader(), fiber, memory)
    p = probs[full.PRIMARY]
    simple = data.base.historical()(memory.b1, q["u"], 601, 30.)
    payload = dict(shared_class=np.array([shared.index(p.split("/")[2]) for p in names]))
    report = dict(shared=shared, queries=len(names), query_digest=data.encode.rows_digest(names), sources=sources(),
                  bank=meta["bank_sha256"], seed=42, splits={}, device=torch.cuda.get_device_name(),
                  metrics=["AP_all", "P100", "AP_200", "P200", "AP_200_fixed_denominator", "balanced_inversion", "no_hit_200"])
    methods = ("B1", "plain", "reflect", "local")
    overlaps = []
    for split, jp in zip(data.SPLITS, (j1, j2), strict=True):
        q0, g, ql, gl, paths, classes, cov, geometry = slots[split]
        gt = routes.tables(fiber, memory, g, memory.photo, "target", "exchange")[0]
        gsame = [i for i, path in enumerate(paths["photo"]) if path.split("/")[2] in shared]
        seen = []
        n = len(ql)
        ct, inv, det = geometry
        compact = [torch.cat((x[:n][jp], x[n:])) for x in (ct, inv, det)]
        collected = defaultdict(list)
        for i in range(0, len(jp), 64):
            sl = slice(i, i + 64)
            _, vis, _, like = common.similarities(q, g, compact, sl)
            geom = (((a["t"][sl] @ gt["h"].T + vis) / 2) * like)
            text = simple[sl] @ g["u"].T
            mat = {"B1": text, "plain": text * (q["p"][sl] @ g["p"].T),
                   "reflect": geom * (a["updated"][sl] @ gt["lex"].T),
                   "local": geom * (p[sl] @ gt["lex"].T)}
            seen.append(torch.stack([mat[k][:, gsame] for k in methods], 0).cpu())
            for key in methods:
                for suffix, val in zip(("metrics", "inversions", "errors_200"), ranks(mat[key], ql[jp[sl]], gl), strict=True):
                    collected[key + "/" + suffix].append(val)
            if i % 512 == 0:
                print(split, i, flush=True)
        overlaps.append(torch.cat(seen, 1))
        payload[split + "/query_index"] = jp
        meta = dict(classes=classes, photo_counts=torch.bincount(gl).tolist(), coverage=cov, results={})
        for key, values in collected.items():
            array = torch.cat(values).numpy()
            payload[split + "/" + key] = array
            if key.endswith("metrics"):
                meta["results"][key.split("/")[0]] = (100 * array.mean(0, dtype=float)).tolist()
        report["splits"][split] = meta
    check = float((overlaps[0] - overlaps[1]).abs().max())
    assert check < 2e-5, check
    report.update(max_shared_score_delta=check, shared_gallery=len(gsame))
    f = data.OUT / "paired.npz"
    np.savez_compressed(f, **payload)
    report["npz_sha256"] = data.encode.sha(f)
    data.encode.write_json(f.with_suffix(".json"), report)
    print(report["queries"], check, {s: a["results"] for s, a in report["splits"].items()}, flush=True)


if __name__ == "__main__":
    run()
