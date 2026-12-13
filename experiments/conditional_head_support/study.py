"""Is widespread support across patches explained by the division of labor among attention heads?"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.layernorm_fiber import common, routes
from experiments.local_lexical_agreement import full
from tf_sbir import conditional_head_support as method
from tf_sbir import patch_logit_evidence as evidence
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch


data = common.data


def sources():
    return {**full.sources(), **common.sources(Path(__file__), Path(method.__file__),
            data.ROOT / "tf_sbir/patch_cue_coupling.py")}


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "full")
    reader = common.capture.reader()
    fiber = Fiber(reader)
    memory = NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    a, _ = routes.tables(fiber, memory, q, memory.draw, "source", "exchange")
    b, _ = routes.tables(fiber, memory, g, memory.photo, "target", "exchange")
    mean = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    dataset = data.encode.Pixels(common.capture.CACHE / "pixels", paths["sketch"])
    hist, stored = defaultdict(list), defaultdict(list)
    error = 0.
    for i, batch in enumerate(threaded_batches(dataset, 48, 2, True)):
        x = batch.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float() / 255
        values, discrepancy = method.from_image(reader, (x - mean) / sd, memory.draw, evidence)
        error = max(error, discrepancy)
        assert error < 1e-4, error
        for k, v in values.items():
            stored[k].append(v)
        if i % 100 == 0:
            print(split, i, error, flush=True)
    affinity = {k: torch.cat(v) for k, v in stored.items()}
    p = a["updated"]
    outcomes = {k: F.normalize(p * x, p=1, dim=1) for k, x in affinity.items()}
    choices = torch.stack((p.argmax(1), outcomes["observed"].argmax(1)), dim=1)
    info = dict(choices=choices.cpu().numpy())
    for name, values in affinity.items():
        info["cost_" + name] = -(p * values.clamp_min(1e-35).log()).sum(1).cpu().numpy()
        info["winner_" + name] = outcomes[name].argmax(1).cpu().numpy()
        info["support_" + name] = values.gather(1, choices).cpu().numpy()
    # The measured sketch profiles are now fixed. Use the archived full rows only for verification.
    previous = data.ROOT.parent / "local-lexical-agreement/results" / f"local-full-{split}.npz"
    assert data.encode.sha(previous) == data.evaluate.read(previous.with_suffix(".json"))["npz_sha256"]
    with np.load(previous) as old:
        np.testing.assert_array_equal(old["query_index"], idx)
        np.testing.assert_array_equal(old["class_id"], ql.numpy())
        hist["control"].append(torch.from_numpy(old["control"]))
        hist["original"].append(torch.from_numpy(old[full.PRIMARY]))
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        _, vis, _, like = common.similarities(q, g, cov, sl)
        geom = ((a["t"][sl] @ b["h"].T + vis) / 2) * like
        for key, z in outcomes.items():
            score = (z[sl] @ b["lex"].T) * geom
            hist[key].append(data.metric(score, ql[sl], gl, split, canonical=i % 2048 == 0))
        if i % 4096 == 0:
            print(split, "scored", i, flush=True)
    data.save("channel", split, hist, ql, gl, idx, cls, coverage, meta, sources(),
              dict(phase="full", b1_replay=err, error=error, reference=data.encode.sha(previous)), info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    run(p.parse_args().split)
