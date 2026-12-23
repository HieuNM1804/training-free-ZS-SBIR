"""Freeze a qualifying B1 lexical combination on Sketchy and replay the frozen definition with KD-SBIR."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.lexical_rank_calibration import b1_words, common as data
from tf_sbir.text_visual_fusion import TextQuery


def sources():
    return {**b1_words.sources(), **data.sources(Path(__file__))}


def freeze():
    target = data.OUT / "b1-transfer-lock.json"
    if target.exists():
        raise FileExistsError(target)
    short = data.evaluate.read(data.OUT / "b1-shortlist.json")
    files = [data.OUT / f"b1-full-{s}.json" for s in data.SPLITS]
    result = [data.evaluate.read(f) for f in files]
    assert all(r["sources"] == short["sources"] == b1_words.sources() for r in result)
    eligible = {}
    for name in short["choices"].values():
        a, b = [r["scores"][name] for r in result]
        if min(a[0], b[0]) >= 75:
            eligible[name] = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]
    if not eligible:
        print("No shortlisted B1 combination meets both full Sketchy thresholds.")
        return
    chosen = max(eligible, key=lambda n: tuple(eligible[n]))
    controls = ["observed", "soft_query", "b1_lexical_only", "wrong_nouns", "without_b1_geometry", "without_visual_geometry"]
    record = {"primary": chosen, "controls": controls, "eligible": eligible, "bank": result[0]["bank"],
              "sources": sources(), "inputs": [data.encode.sha(f) for f in files], "seed": 42, "roles": ["drawing", "photo"],
              "evaluators": {"sketchy_1": [0, 100], "sketchy_2": [200, 200], "tuberlin": [0, 100]},
              "original_rows": True, "single_image": True, "temporal_order": "Locked after Sketchy, before TU retrieval."}
    data.encode.write_json(target, record)
    print(chosen, data.encode.sha(target))


def stable_read(qp, native, model, k, beta, mode):
    z = F.normalize(native.double(), dim=1)
    for axis in (model.domain, model.common):
        z = F.normalize(z - (z @ axis) @ axis.T, dim=1)
    z = F.normalize((z @ model.input_basis) * model.input_scale, dim=1)
    vals, ids = (z @ model.atoms.T).topk(k, dim=1)
    b1 = torch.zeros_like(qp).scatter_(1, ids, (beta * vals).softmax(1).float())
    def combine(b):
        if mode == "mixture":
            return .5 * (b + qp)
        if mode == "log_pool":
            return F.normalize((b * qp).sqrt(), p=1, dim=1)
        raise ValueError(mode)
    return b1, combine(b1), combine(b1.roll(301, 1))


@torch.inference_mode()
def confirm(split, digest):
    data.setup()
    lock = data.OUT / "b1-transfer-lock.json"
    assert data.encode.sha(lock) == digest
    cfg = data.evaluate.read(lock)
    assert cfg["sources"] == sources()
    if split == "tuberlin":
        for s in data.SPLITS:
            stats = data.evaluate.read(data.OUT / f"b1-confirm-{s}.json")
            assert stats["lock"] == digest and stats["replay_error"] < 1e-6
    mode, k, beta = cfg["primary"].split("/")
    q, g, qp, ql, gl, paths, classes, cov, idx, meta, err, _ = data.prepare(split, "full")
    assert meta["bank_sha256"] == cfg["bank"]
    model = TextQuery(data.ROOT / "baselines/text601_k8_sum/constants.pt")
    out = {n: [] for n in [cfg["primary"], *cfg["controls"]]}
    derivation_error = 0.
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        independently_derived, direct_combo, wrong = stable_read(qp[sl], q["u"][sl], model, int(k), int(beta), mode)
        p, product, arithmetic = b1_words.read(qp[sl], q["b1_p"][sl], int(k), int(beta))
        combo = arithmetic if mode == "mixture" else product
        derivation_error = max(derivation_error, float((direct_combo - combo).abs().max()),
                               float((independently_derived - p).abs().max()))
        text = q["b1_dual"][sl] @ g["h"].T
        visual = q["v"][sl] @ g["v"].T
        geom = .5 * (text + visual)
        w = combo @ g["p"].T
        scores = {cfg["primary"]: w * geom, "observed": (qp[sl] @ g["p"].T) * geom,
                  "soft_query": (F.normalize(qp[sl].sqrt(), p=1, dim=1) @ g["p"].T) * geom,
                  "b1_lexical_only": (p @ g["p"].T) * geom, "wrong_nouns": (wrong @ g["p"].T) * geom,
                  "without_b1_geometry": w * visual, "without_visual_geometry": w * text}
        for name, x in scores.items():
            out[name].append(data.evaluate.evaluate_batch(list(zip(x.cpu(), ql[sl], strict=True)), gl, *cfg["evaluators"][split]))
        if i % 2048 == 0:
            print(split, i, flush=True)
    replay = None
    if split in data.SPLITS:
        with np.load(data.OUT / f"b1-full-{split}.npz") as original:
            np.testing.assert_array_equal(idx, original["query_index"])
            replay = float(np.abs(torch.cat(out[cfg["primary"]]).numpy() - original[cfg["primary"]]).max())
    data.save("b1-confirm", split, out, ql, gl, idx, classes, cov, meta, sources(),
              {"lock": digest, "primary": cfg["primary"], "replay_error": replay,
               "alternate_derivation_max_abs_probability": derivation_error, "b1_replay_error": err})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--freeze", action="store_true")
    cli.add_argument("--split", choices=(*data.SPLITS, "tuberlin"))
    cli.add_argument("--lock")
    args = cli.parse_args()
    if args.freeze:
        freeze()
    else:
        if not args.lock:
            cli.error("Specify the SHA-256 of the frozen decision")
        confirm(args.split, args.lock)
