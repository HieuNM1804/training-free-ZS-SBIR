"""Cross three fixed lexical readouts and the existing independent visual covariance likelihood."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from experiments.depiction_cross_moments import gaussian
from experiments.lexical_rank_calibration import common as data
from tf_sbir import noun_response_transport as model


def sources():
    return {**gaussian.sources(), **data.sources(Path(__file__), Path(model.__file__))}


def features(split, phase="full", controls=False):
    q, g, qp, ql, gl, paths, classes, cov, idx, meta, err, _ = data.prepare(split, phase)
    words = data.word_banks()
    anchor = torch.load(data.base.REF / "anchors.pt", mmap=True, weights_only=True)["native"].cuda()
    bank = model.reference(anchor, words)
    qraw = torch.cat([model.centered_response(x, words["source"]) for x in q["u"].split(128)])
    corrected = model.read(qp, qraw, bank, "source", "common", "affine")
    p = {"original": qp, "soft": F.normalize(qp.sqrt(), p=1, dim=1),
         "affine_soft": F.normalize(corrected.sqrt(), p=1, dim=1)}
    paths0 = [paths["sketch"][j] for j in idx] + paths["photo"]
    reps = gaussian.archive(paths0, split, "mean", controls, meta["bank_sha256"])
    return q, g, p, reps, ql, gl, classes, cov, idx, meta, err


def batch_scores(sl, q, g, p, reps, nq):
    b = q["b1_dual"][sl] @ g["h"].T
    v = q["v"][sl] @ g["v"].T
    geom = (b + v) / 2
    likelihood = {}
    for name in ("joint", "marginal", "flipped_joint"):
        if name not in reps:
            continue
        qinv, qdet = reps["marginal" if name == "marginal" else "joint"][1:]
        gcov, _, gdet = reps[name]
        likelihood[name] = (-gaussian.divergence(qinv[sl], qdet[sl], gcov[nq:], gdet[nq:])).exp()
    for name, probs in p.items():
        w = probs[sl] @ g["p"].T
        for gn, score in (("half", geom), ("visual", v), ("b1", b)):
            yield name + "/" + gn, w * score
            yield name + "/" + gn + "/joint", (w * score) * likelihood["joint"]
        yield name + "/words", w
        if name == "affine_soft":
            for tag in ("flipped_joint", "marginal"):
                if tag in likelihood:
                    yield name + "/half/" + tag, (w * geom) * likelihood[tag]


@torch.inference_mode()
def run(split):
    data.setup()
    start = time.monotonic()
    q,g,p,reps,ql,gl,classes,cov,idx,meta,err = features(split, controls=True)
    scores = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, min(i + 64, len(ql)))
        for name, x in batch_scores(sl, q, g, p, reps, len(ql)):
            scores[name].append(data.metric(x, ql[sl], gl, split, canonical=i % 4096 == 0))
        if i % 4096 == 0:
            print(split, i, flush=True)
    arr = {k: torch.cat(v).numpy()[:, 0] for k, v in scores.items()}
    ci = {}
    for name in ("soft/half/joint", "affine_soft/half/joint"):
        for ctrl in ("original/half/joint", name.rsplit("/", 1)[0], "soft/half", "affine_soft/half/marginal"):
            ci[name + "_vs_" + ctrl] = data.base.ci(arr[name], arr[ctrl], ql.numpy())
    data.save("factorial", split, scores, ql, gl, idx, classes, cov, meta, sources(),
              {"b1_replay_error": err, "paired_95ci": ci, "seconds": time.monotonic() - start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=data.SPLITS, required=True)
    run(parser.parse_args().split)
