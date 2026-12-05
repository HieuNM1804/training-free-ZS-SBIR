"""Test shared public-word evidence and candidate-specific spatial participation on complete galleries."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.lexical_rank_calibration import common as data
from tf_sbir import shared_noun_races as race


MODES = ("unit", "diffuse", "localized")
WIDTHS = (8, 32)


def sources():
    return data.sources(Path(__file__), Path(race.__file__))


def select():
    files = [data.OUT / f"pilot-{s}.json" for s in data.SPLITS]
    runs = [data.evaluate.read(f) for f in files]
    assert all(r["sources"] == sources() for r in runs)
    means = {n: np.mean([r["scores"][n] for r in runs], axis=0).tolist() for n in runs[0]["scores"]}
    best = {m: max((n for n in means if n.endswith("/" + m)), key=lambda n: tuple(means[n])) for m in MODES}
    main = max((best["diffuse"], best["localized"]), key=lambda n: tuple(means[n]))
    data.encode.write_json(data.OUT / "shortlist.json", {"sources": sources(), "selected": best,
               "primary": main, "means": means, "pilot_sha256": [data.encode.sha(f) for f in files]})
    print(best, main, flush=True)


def support(paths, native, through, words):
    out = torch.empty((len(paths), len(words)), device=native.device)
    for dst, part in data.patches(paths, through, ("directions", "mass", "variation")):
        out[dst] = race.participation(native[dst], part["directions"], part["mass"], part["variation"], words)
    assert torch.isfinite(out).all()
    return out


def plan(phase):
    if phase == "pilot":
        return {(k, t): list(MODES) for k in WIDTHS for t in ("original", "soft")}, None
    lock = data.evaluate.read(data.OUT / "shortlist.json")
    assert lock["sources"] == sources()
    by = defaultdict(set)
    for n in lock["selected"].values():
        k, temp, mode = n.split("/")
        by[int(k), temp].update((mode, "unit"))
    k, temp, mode = lock["primary"].split("/")
    by[int(k), temp].update((mode + "_wrong", mode + "_constant"))
    return {key: sorted(vals) for key, vals in by.items()}, lock["primary"]


def gate(qp, gp, rq, rg, k, modes):
    prob, ids = qp.topk(k, dim=1, sorted=True)
    support_q = rq.gather(1, ids)
    pieces = defaultdict(list)
    for j in range(0, len(gp), 1024):
        x = gp[j:j + 1024].T[ids].transpose(1, 2)
        y = rg[j:j + 1024].T[ids].transpose(1, 2)
        terms = race.ordered_terms(prob, x, support_q, y)
        for mode in modes:
            pieces[mode].append(race.shared(terms, mode))
        pieces["independent"].append((prob[:, None, :] * x).sum(2))
        pieces["maximal"].append(torch.minimum(prob[:, None, :], x).sum(2))
    return {n: torch.cat(v, dim=1) for n, v in pieces.items()}


@torch.inference_mode()
def run(split, phase):
    data.setup()
    verified = race.verify()
    start = time.monotonic()
    settings, primary = plan(phase)
    q, g, qp, ql, gl, paths, classes, cov, idx, meta, err, through = data.prepare(split, phase)
    words = data.word_banks()
    rq = support([paths["sketch"][j] for j in idx], q["u"], through, words["source"])
    rg = support(paths["photo"], g["u"], through, words["target"])
    qsoft = F.normalize(qp.sqrt(), p=1, dim=1)
    print(split, phase, "features ready", round(time.monotonic() - start, 1), flush=True)
    results = defaultdict(list)
    for i in range(0, len(ql), 32):
        sl = slice(i, i + 32)
        text = q["b1_dual"][sl] @ g["h"].T
        visual = q["v"][sl] @ g["v"].T
        geom = (text + visual) / 2
        def record(name, x):
            results[name].append(data.metric(x, ql[sl], gl, split, canonical=i % 4096 == 0))
        record("observed", (qp[sl] @ g["p"].T) * geom)
        record("soft/query", (qsoft[sl] @ g["p"].T) * geom)
        for (k, temp), modes in settings.items():
            inp = (qsoft if temp == "soft" else qp)[sl]
            vals = gate(inp, g["p"], rq[sl], rg, k, modes)
            for name, value in vals.items():
                tag = f"{k}/{temp}/{name}"
                record(tag, geom * value)
                if tag == primary:
                    record(tag + "/words", value)
                    record(tag + "/b1", text * value)
                    record(tag + "/visual", visual * value)
        if i % 2048 == 0:
            print(split, phase, i, flush=True)
    ci, diag, extra = {}, {}, {}
    if primary:
        arr = {n: torch.cat(v).numpy()[:, 0] for n, v in results.items()}
        prefix = primary.rsplit("/", 1)[0] + "/"
        for n in ("observed", "soft/query", prefix + "unit", prefix + "independent", prefix + "maximal",
                  primary + "_constant", primary + "_wrong"):
            ci[n] = data.base.ci(arr[primary], arr[n], ql.numpy())
        # Evaluate whether a noun's spatial support in one sketch predicts its persistence in its source photo.
        # No matched source, class or second sketch has entered the retrieval scores above.
        source = data.source_photos(paths, g["p"])[0][idx]
        ranks = qp.argsort(dim=1, descending=True)[:, :8]
        s = rq.gather(1, ranks)
        gain = source.gather(1, ranks).clamp_min(1e-30).log() - qp.gather(1, ranks).clamp_min(1e-30).log()
        from scipy.stats import spearmanr
        diag["spearman_source_log_gain_at_each_sketch_rank"] = [
            float(spearmanr(s[:, j].cpu().numpy(), gain[:, j].cpu().numpy()).statistic) for j in range(8)]
        extra = {"support_at_rank": s.cpu().numpy(), "source_gain_at_rank": gain.cpu().numpy()}
    data.save(phase, split, results, ql, gl, idx, classes, cov, meta, sources(),
              {"phase": phase, "primary": primary, "paired_95ci": ci, "diagnostics": diag,
               "closed_form_error": verified, "b1_replay_error": err, "seconds": time.monotonic() - start}, extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=data.SPLITS)
    parser.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--shortlist", action="store_true")
    args = parser.parse_args()
    if args.shortlist:
        select()
    else:
        run(args.split, args.phase)
