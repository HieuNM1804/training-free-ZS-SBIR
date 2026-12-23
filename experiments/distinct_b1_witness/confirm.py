"""Confirm the strongest complete single-sketch ranking and guard the separate transfer benchmark."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.distinct_b1_witness import study
from experiments.lexical_rank_calibration import common as data


def sources():
    return {**study.sources(), **data.sources(Path(__file__))}


def freeze():
    result = data.OUT / "decision.json"
    if result.exists():
        raise FileExistsError(result)
    pilot = data.evaluate.read(data.OUT / "shortlist.json")
    files = [data.OUT / f"full-{s}.json" for s in data.SPLITS]
    rows = [data.evaluate.read(f) for f in files]
    assert all(r["sources"] == pilot["sources"] == study.sources() for r in rows)
    nominated = sorted(set(pilot["selected"].values()) | {"independent/601/10", "independent/601/10/density"})
    names = [n for n in rows[0]["scores"] if n.split("/")[0] in study.MODES and
             (len(n.split("/")) == 3 or n.endswith("/density"))]
    candidates = {n: [r["scores"][n] for r in rows] for n in names}
    eligible = [n for n in nominated if all(v[0] >= 75 for v in candidates[n])]
    def criterion(n):
        return tuple(np.mean(candidates[n], axis=0))
    primary = max(eligible or nominated, key=criterion)
    closest = max(names, key=lambda n: (min(x[0] for x in candidates[n]), criterion(n)))
    controls = {"previous", "visual", "words", primary, closest}
    for name in (primary, closest):
        m, k, beta, *_ = name.split("/")
        controls.add(f"independent/{k}/{beta}" + ("/density" if name.endswith("/density") else ""))
        if m != "independent":
            controls.add(f"{m}/{k}/{beta}/wrong")
    data.encode.write_json(result, {"sources": sources(), "seed": 42, "primary": primary, "closest": closest,
               "controls": sorted(controls), "transfer_eligible": bool(eligible), "scores": candidates, "nominated": nominated,
               "sketchy_full_sha256": [data.encode.sha(f) for f in files], "anchor_sha256": rows[0]["bank"],
               "input": "One original image, all official query and photo rows."})
    print(primary, closest, bool(eligible), data.encode.sha(result))


@torch.inference_mode()
def confirm(split, sha):
    data.setup()
    file = data.OUT / "decision.json"
    assert data.encode.sha(file) == sha
    lock = data.evaluate.read(file)
    assert lock["sources"] == sources()
    if split == "tuberlin":
        assert lock["transfer_eligible"]
        for s in data.SPLITS:
            record = data.evaluate.read(data.OUT / f"canonical-{s}.json")
            assert record["decision_sha256"] == sha and max(record["per_query_errors"].values()) < 1e-6
    q, g, lex, logits, atoms, reps, ql, gl, classes, cov, idx, meta, err = study.data_for(split, "full")
    assert meta["bank_sha256"] == lock["anchor_sha256"]
    plans = defaultdict(set)
    for tag in lock["controls"]:
        if "/" in tag:
            mode, k, b, *_ = tag.split("/")
            plans[int(k), int(b)].add(mode)
    candidates = lock["controls"]
    rank = defaultdict(list)
    ks = (200, 200) if split == "sketchy_2" else (0, 100)
    for i in range(0, len(ql), 64):
        sl = slice(i, min(i + 64, len(ql)))
        mats, _ = study.make_batch(q, g, lex, logits, atoms, reps, sl, len(ql), plans, True)
        for n in candidates:
            rank[n].append(data.evaluate.evaluate_batch(list(zip(mats[n].cpu(), ql[sl], strict=True)), gl, *ks))
        if i % 4096 == 0:
            print(split, i, flush=True)
    errors = {}
    if split in data.SPLITS:
        with np.load(data.OUT / f"full-{split}.npz") as first:
            np.testing.assert_array_equal(first["query_index"], idx)
            for key in candidates:
                errors[key] = float(np.abs(torch.cat(rank[key]).numpy() - first[key]).max())
    data.save("canonical", split, rank, ql, gl, idx, classes, cov, meta, sources(),
              {"decision_sha256": sha, "primary": lock["primary"], "closest": lock["closest"],
               "per_query_errors": errors, "transfer_eligible": lock["transfer_eligible"], "b1_replay_error": err})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--freeze", action="store_true")
    cli.add_argument("--split", choices=(*data.SPLITS, "tuberlin"))
    cli.add_argument("--lock")
    a = cli.parse_args()
    if a.freeze:
        freeze()
    else:
        confirm(a.split, a.lock)
