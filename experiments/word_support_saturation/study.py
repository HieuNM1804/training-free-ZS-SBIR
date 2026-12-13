"""A prior-invariance falsification test, with no search over support definitions or temperature."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.layernorm_fiber import common, routes
from experiments.local_lexical_agreement import full
from tf_sbir import patch_logit_evidence as evidence
from tf_sbir import word_support_saturation as method
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch


data = common.data


def sources():
    return {**full.sources(), **common.sources(Path(__file__), Path(method.__file__))}


def readout(reader, paths, words):
    mean = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    dataset = data.encode.Pixels(common.capture.CACHE / "pixels", paths)
    values, errors = defaultdict(list), defaultdict(float)
    for i, b in enumerate(threaded_batches(dataset, 48, 2, True)):
        x = b.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float() / 255
        fields, mass, logits, z = method.capture(reader, (x - mean) / sd, words, evidence)
        if i % 25 == 0:
            result = method.audit(mass, logits, fields, z)
            for k, value in result.items():
                errors[k] = max(errors[k], abs(value) if k != "minimum_derivative" else max(-value, 0.))
        errors["order_all"] = max(errors["order_all"], float((fields["exclusive"] - fields["observed"]).max()))
        errors["sign_all"] = max(errors["sign_all"], -float(fields["derivative"].min()))
        assert max(errors.values()) < 2e-8, errors
        for k, v in fields.items():
            assert torch.isfinite(v).all()
            values[k].append(v.float().cpu())
        if i % 90 == 0:
            print(i, dict(errors), flush=True)
    return {k: torch.cat(v).cuda() for k, v in values.items()}, dict(errors)


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "full")
    reader = common.capture.reader()
    fiber = Fiber(reader)
    memory = NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    a, _ = routes.tables(fiber, memory, q, memory.draw, "source", "exchange")
    b, _ = routes.tables(fiber, memory, g, memory.photo, "target", "exchange")
    fields, checks = readout(reader, paths["sketch"], memory.draw)
    p = a["updated"].clamp_min(1e-35).log()
    observed = (p + fields["observed"]).softmax(1)
    penalty = fields["exclusive"] - fields["observed"]
    exclusive = (p + fields["exclusive"]).softmax(1)
    shuffled = (p + fields["observed"] + penalty.roll(301, 1)).softmax(1)
    # The simple lexical reference deliberately excludes the hidden intervention,
    # visual whitening, B1 prior and covariance. Keep the same B1 text query.
    simple = data.base.historical()(memory.b1, q["u"], 601, 30)
    raw = q["p"].clamp_min(1e-35).log()
    short = {k: (raw + fields[k]).softmax(1) for k in ("exclusive", "observed")}
    outcomes = dict(observed=observed, exclusive=exclusive, shuffled=shuffled)
    choices = torch.stack([x.argmax(1) for x in (a["updated"], observed, exclusive)], dim=1)
    record = dict(choices=choices.cpu().numpy())
    for k, v in fields.items():
        record["choice_" + k] = v.gather(1, choices).cpu().numpy()
    record["logprior"] = p.gather(1, choices).cpu().numpy()
    record["mass_change"] = (.5 * (exclusive - observed).abs().sum(1)).cpu().numpy()
    hist = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        _, vis, _, like = common.similarities(q, g, cov, sl)
        geom = ((a["t"][sl] @ b["h"].T + vis) / 2) * like
        for k, z in outcomes.items():
            score = (z[sl] @ b["lex"].T) * geom
            hist[k].append(data.metric(score, ql[sl], gl, split, canonical=i % 4096 == 0))
        text = simple[sl] @ g["u"].T
        for k, z in short.items():
            score = (z[sl] @ g["p"].T) * text
            hist["simple/" + k].append(data.metric(score, ql[sl], gl, split, canonical=i % 4096 == 0))
        if i % 4096 == 0:
            print(split, "ranked", i, flush=True)
    audits = {}
    old_root = data.ROOT.parent / "local-lexical-agreement/results"
    for name, key, previous in (("control", "control", "local-full"), ("simple/base", "raw-word-times-B1", "comparison")):
        f = old_root / f"{previous}-{split}.npz"
        assert data.encode.sha(f) == data.evaluate.read(f.with_suffix(".json"))["npz_sha256"]
        audits[previous] = data.encode.sha(f)
        with np.load(f) as old:
            np.testing.assert_array_equal(idx, old["query_index"])
            np.testing.assert_array_equal(ql.numpy(), old["class_id"])
            hist[name].append(torch.from_numpy(old[key]))
    data.save("saturation", split, hist, ql, gl, idx, cls, coverage, meta, sources(),
              dict(phase="full", b1_replay=err, checks=checks, archived=audits, primary="exclusive"), record)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    run(p.parse_args().split)
