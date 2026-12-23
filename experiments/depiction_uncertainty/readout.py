"""Test the original spatial posteriors with visual or B1 geometry, including matched-entropy controls."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.depiction_uncertainty import measurement as data
from experiments.patch_evidence_cancellation import study as spatial
from experiments.query_cue_dependence import study as base
from experiments.text_visual_fusion import evaluate
from tf_sbir.text_visual_fusion import TextQuery


ARMS = {
    "native": ("joint", "visual", "rebuilt"),
    "exact": ("joint", "visual"),
    "value": ("joint", "half", "visual", "rebuilt"),
    "coordinate": ("visual",),
    "entropy_exact": ("visual",),
    "entropy_value": ("joint", "visual"),
}


@torch.inference_mode()
def run(split):
    data.setup()
    start = time.monotonic()
    hashes = data.sources(Path(__file__), Path(spatial.__file__))
    q, g, ql, gl, paths, classes, coverage, idx, meta, err = base.prepare(split, "full", 601, 10)
    pred = {"native": q["p"]}
    fields = {"exact_mix": "exact", "coordinate_control_mix": "coordinate", "value_control_mix": "value"}
    for tag in fields.values():
        pred[tag] = torch.empty_like(q["p"])
    through = evaluate.read(base.CACHE / split / "ready.json")["through_chunk"]
    for dst, parts in data.sketch_patches(paths["sketch"], through, fields):
        for name, tag in fields.items():
            pred[tag][dst] = parts[name]
    logits = q["p"].clamp_min(1e-30).log()
    for tag in ("exact", "value"):
        pred["entropy_" + tag] = spatial.entropy_matched(logits, pred[tag])
    model = TextQuery(data.ROOT / "baselines/text601_k8_sum/constants.pt")
    results = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        visual = q["v"][sl] @ g["v"].T
        text = q["b1_dual"][sl] @ g["h"].T
        geometry = {"joint": .75 * text + .25 * visual, "visual": visual, "half": .5 * (text + visual)}
        for tag, settings in ARMS.items():
            p = pred[tag][sl]
            word = p @ g["p"].T
            if "rebuilt" in settings:
                rebuilt = F.normalize((p.double() @ model.output_atoms).float(), dim=1)
                geometry["rebuilt"] = .5 * (rebuilt @ g["u"].T + visual)
            for setting in settings:
                score = word * geometry[setting]
                values = data.metric(score, ql[sl], gl, split, canonical=i % 2048 == 0)
                results[f"{tag}/{setting}"].append(values)
        if i % 4096 == 0:
            print(split, i, flush=True)
    diagnostics, valid = data.predictive_scores(paths["sketch"], q["p"], pred)
    interval = {"value_minus_entropy_value_" + title:
                base.ci(diagnostics["value"][valid, col], diagnostics["entropy_value"][valid, col], ql.numpy()[valid])
                for col, title in enumerate(("cross_entropy", "squared_distance"))}
    # base.ci reports 100 times the raw difference. Here return the original units.
    interval = {k: [x / 100 for x in v] for k, v in interval.items()}
    data.write("readout-full", split, results, diagnostics, valid, ql, gl, idx, classes, coverage,
               hashes, meta["bank_sha256"], {"peer_paired_95ci": interval, "seconds": time.monotonic() - start,
                                             "b1_replay_error": err})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=data.SPLITS[:2])
    run(parser.parse_args().split)
