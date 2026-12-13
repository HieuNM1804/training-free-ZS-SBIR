"""Test the proposed spatial reliability interpretation on human redraws and source photos."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.layernorm_fiber import common, routes
from experiments.local_lexical_agreement import full, study
from experiments.query_cue_dependence import crossover
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.local_lexical_agreement import restore_order
from tf_sbir.single_noun import NounMatch


data = common.data


def sources():
    return {**full.sources(), **common.sources(Path(__file__), Path(crossover.__file__))}


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "full")
    reader = common.capture.reader()
    fiber = Fiber(reader)
    memory = NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    a, _ = routes.tables(fiber, memory, q, memory.draw, "source", "exchange")
    b, _ = routes.tables(fiber, memory, g, memory.photo, "target", "exchange")
    probs, error = study.pool(q, paths["sketch"], reader, fiber, memory)
    old, new = a["updated"], probs[full.PRIMARY]
    order = restore_order(new, old)
    profile = restore_order(old, new)
    assert torch.equal(order.sort(1).values, old.sort(1).values)
    assert torch.equal(profile.sort(1).values, new.sort(1).values)
    hist = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        _, vis, _, like = common.similarities(q, g, cov, sl)
        geom = ((a["t"][sl] @ b["h"].T + vis) / 2) * like
        for key, p in (("order", order), ("profile", profile)):
            score = (p[sl] @ b["lex"].T) * geom
            hist[key].append(data.metric(score, ql[sl], gl, split, canonical=i % 4096 == 0))
    # The identity and category of the depicted object first enter here, after scoring.
    original = data.OUT / f"local-full-{split}.npz"
    assert data.encode.sha(original) == data.evaluate.read(original.with_suffix(".json"))["npz_sha256"]
    with np.load(original) as ref:
        np.testing.assert_array_equal(idx, ref["query_index"])
        for key in (full.PRIMARY, "control"):
            hist[key].append(torch.from_numpy(ref[key]))
    print(split, "ranking complete", flush=True)
    perm, _ = crossover.make_assignments(paths["sketch"], ql.numpy(), 0)
    source, _, _ = data.source_photos(paths, g["p"])
    eligible = perm["instance"] != idx
    choices = torch.stack((old.argmax(1), new.argmax(1)), dim=1)
    change = (choices[:, 0] != choices[:, 1]).cpu().numpy()
    keep = eligible & change
    extras = dict(eligible=eligible, change=change, choices=choices.cpu().numpy())
    summary = {}
    # Independent CLIP ranking on the target, with no reflection or lexical pooling.
    for name, target in (("redraw", q["p"][perm["instance"]]), ("source", source),
                         ("class", q["p"][perm["class"]]), ("unrelated", q["p"][perm["other_class"]])):
        pair = target.gather(1, choices)
        advantage = (pair[:, 1] > pair[:, 0]).float() + .5 * (pair[:, 1] == pair[:, 0]).float()
        extras[name + "_win"] = advantage.cpu().numpy()
        extras[name + "_pair"] = pair.cpu().numpy()
        values = extras[name + "_win"][keep]
        summary[name] = dict(rate=float(values.mean(dtype=float)), interval=data.base.ci(
                    values, np.zeros_like(values), ql.numpy()[keep]))
    data.save("spatial-test", split, hist, ql, gl, idx, cls, coverage, meta, sources(),
              dict(phase="full", b1_replay=err, error=error, predictions=summary, flipped=int(keep.sum()),
                   eligible=int(eligible.sum()), primary=full.PRIMARY, prior=data.encode.sha(original)), extras)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    run(p.parse_args().split)
