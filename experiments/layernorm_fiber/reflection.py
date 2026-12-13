"""Final-block reflection and channel-specific ablations under identical score geometry."""

import argparse
from collections import defaultdict
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F

from experiments.layernorm_fiber import common, confirm, routes
from tf_sbir import single_noun
from tf_sbir.layernorm_fiber import Fiber, orbit, reject


data = common.data
PRIMARY = "exchange/full"
CONTROL = "carrier/lex"
DECISION = data.OUT / "reflection-lock.json"


def sources():
    return {**confirm.sources(), **common.sources(Path(__file__), Path(routes.__file__))}


def pilot():
    names = [data.OUT / f"routes-pilot-{s}.json" for s in data.SPLITS]
    inputs = list(map(data.evaluate.read, names))
    for r in inputs:
        assert r["phase"] == "pilot" and r["sources"].items() <= sources().items()
    avg = {k: np.mean([x["scores"][k] for x in inputs], axis=0).tolist() for k in inputs[0]["scores"]}
    best = max(avg, key=lambda k: tuple(avg[k]))
    assert best == PRIMARY
    return [data.encode.sha(f) for f in names]


def lock():
    paths = [data.OUT / f"reflection-{s}.json" for s in data.SPLITS]
    results = list(map(data.evaluate.read, paths))
    assert not DECISION.exists()
    for r, file, s in zip(results, paths, data.SPLITS, strict=True):
        assert r["sources"] == sources() and r["primary"] == PRIMARY and r["pilot"] == pilot()
        assert r["bank"] == results[0]["bank"] and r["scores"][PRIMARY][0] >= 75.
        previous = data.evaluate.read(data.OUT / f"canonical-{s}.json")
        assert r["bank"] == previous["bank"] and r["coverage"] == previous["coverage"]
        assert data.encode.sha(file.with_suffix(".npz")) == r["npz_sha256"]
        with np.load(file.with_suffix(".npz"), allow_pickle=False) as a:
            np.testing.assert_array_equal(a["query_index"], np.arange(r["queries"]))
            for k, values in r["scores"].items():
                np.testing.assert_allclose(100 * a[k].mean(0, dtype=np.float64), values, rtol=0, atol=1e-7)
        assert abs(r["scores"][CONTROL][0] - previous["scores"][confirm.PRIMARY][0]) < 1e-4
    means = {k: np.mean([r["scores"][k] for r in results], axis=0).tolist() for k in (PRIMARY, CONTROL)}
    assert tuple(means[PRIMARY]) > tuple(means[CONTROL])
    data.encode.write_json(DECISION, dict(primary=PRIMARY, comparison=CONTROL, sources=sources(),
        pilot=pilot(), full=[data.encode.sha(p) for p in paths], means=means, seed=42,
        checkpoint=common.capture.CHECKPOINT_SHA, bank=results[0]["bank"], prior_tu_observed=True,
        description="Constrained reflection about the carrier, B1 601/10 posterior and 601/30 dual cosine recomputed."))
    print(data.encode.sha(DECISION), means, flush=True)


def placebo(reader, c, m):
    h = c + m
    fixed = reader.mlp(h)
    normal = F.normalize(fixed @ reader.basis)
    z = reject(h @ reader.basis, normal)
    a = F.normalize(reject(c @ reader.basis, normal))
    delta = -2 * reject(z, a)
    unit = F.normalize(z)
    parallel = (delta * unit).sum(1, keepdim=True) * unit
    tangent = delta - parallel
    other = reject(reject(tangent.roll(73, 1), normal), unit)
    other = reject(other, F.normalize(tangent))
    matched = (parallel + tangent.norm(dim=1, keepdim=True) * F.normalize(other)) @ reader.basis.T
    error = max(float((reader.readout(h + matched) - reader.readout(h)).abs().max()),
                float((reader.readout(h + fixed + matched) - reader.readout(h + fixed)).abs().max()),
                float(((matched.norm(dim=1) - delta.norm(dim=1)) / h.norm(dim=1)).abs().max()),
                float(((z + delta - 2 * reject(z + delta, a)) - z).abs().max()))
    assert error < 1e-4
    return reader.apply(h, fixed, matched, "joint"), error


def table(fiber, model, x, words, role, mode):
    if mode != "matched":
        return routes.tables(fiber, model, x, words, role, mode)
    # Reuse the same lexical and dual updates for the matched angular intervention.
    outputs = defaultdict(list)
    maximum = 0.
    for i in range(0, len(x["m"]), 128):
        sl = slice(i, i + 128)
        u, error = placebo(fiber, x["c"][sl], x["m"][sl])
        maximum = max(error, maximum)
        change = 100 * ((u - x["u"][sl]) @ words.T)
        if role == "source":
            b1 = model.prior(u, 601, 10).float().clamp_min(1e-35).log()
            local = x["mix"][sl].clamp_min(1e-35).log() + change
            outputs["updated"].append((.5 * (local + b1)).softmax(1))
            outputs["t"].append(F.normalize(model.prior(u, 601, 30).float() @ model.dual_atoms))
        else:
            outputs["lex"].append((x["lex"][sl].clamp_min(1e-35).log() + change).softmax(1))
            outputs["h"].append(F.normalize(u @ model.white))
    return {n: torch.cat(v) for n, v in outputs.items()}, maximum


@torch.inference_mode()
def run(split, sha=None, commit=None):
    data.setup()
    transfer = split == "tuberlin"
    if transfer:
        assert sha == data.encode.sha(DECISION) and re.fullmatch("[a-f0-9]{40}", commit)
        record = data.evaluate.read(DECISION)
        assert record["primary"] == PRIMARY and record["sources"] == sources()
        assert record["pilot"] == pilot() and record["checkpoint"] == common.capture.CHECKPOINT_SHA
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "full")
    assert (len(ql), len(gl)) == confirm.COUNTS[split]
    if transfer:
        assert meta["bank_sha256"] == record["bank"]
    model = single_noun.NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    fiber = Fiber(common.capture.reader())
    words = data.word_banks()
    tables, checks = {}, {}
    modes = ("carrier", "exchange") if transfer else ("carrier", "exchange", "away", "matched")
    for mode in modes:
        query, qe = table(fiber, model, q, words["source"], "source", mode)
        gallery, ge = table(fiber, model, g, words["target"], "target", mode)
        checks[mode] = max(qe, ge)
        tables[mode] = query, gallery
    hist = defaultdict(list)
    metric = (200, 200) if split == "sketchy_2" else (0, 100)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        b, v, _, like = common.similarities(q, g, cov, sl)
        for mode, (query, gallery) in tables.items():
            cosine = query["t"][sl] @ gallery["h"].T
            updated = query["updated"][sl] @ gallery["lex"].T
            arms = {"full": (updated, cosine)}
            if mode in ("carrier", "exchange"):
                lex = query["lex"][sl] @ gallery["lex"].T
                arms["lex"] = lex, b
                if mode == "exchange":
                    arms.update(geometry=(lex, cosine), posterior=(updated, b))
            for name, (word, text) in arms.items():
                key = mode + "/" + name
                official = key in (PRIMARY, CONTROL)
                if transfer and not official:
                    continue
                score = word * ((text + v) / 2 * like)
                if official:
                    batch = list(zip(score.cpu(), ql[sl], strict=True))
                    values = data.evaluate.evaluate_batch(batch, gl, *metric)
                else:
                    values = data.metric(score, ql[sl], gl, split, canonical=i % 4096 == 0)
                hist[key].append(values)
        if i % 4096 == 0:
            print(split, i, checks, flush=True)
    a = {k: torch.cat(v).numpy()[:, 0] for k, v in hist.items()}
    ci = {k: data.base.ci(a[PRIMARY], a[k], ql.numpy()) for k in a if k != PRIMARY}
    data.save("reflection", split, hist, ql, gl, idx, cls, coverage, meta, sources(),
              dict(primary=PRIMARY, pilot=pilot(), checks=checks, paired_ci=ci, b1_replay=err,
                   lock=sha, commit=commit, canonical=[PRIMARY, CONTROL]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=(*confirm.COUNTS, "lock"))
    p.add_argument("--sha")
    p.add_argument("--commit")
    args = p.parse_args()
    if args.action == "lock":
        lock()
    else:
        run(args.action, args.sha, args.commit)
