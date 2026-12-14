"""An extreme structural match should be evidence for a rare instance, not a requirement for all positives."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from experiments.structural_rank_evidence import diagnose, reference
from experiments.paired_domain_geometry import probe
from tf_sbir import conditional_structural_rank as model


data = reference.data
cross = reference.cross
study = reference.study
PRIMARY = "conditional"
CONTROLS = ("local", "independent", "bank", "uniform", "wrong_word", "wrong_grid", "cka")


def sources():
    return {**diagnose.sources(), **study.original.capture.common.sources(Path(__file__), Path(model.__file__), Path(probe.__file__))}


def counters(q, g, ranks, tables, geom):
    lexical = q @ g.T
    yield "local", geom*lexical
    for kind in ("bank", "uniform"):
        yield kind, geom*(lexical*tables[kind][ranks["joint"], 0])
    for word, layout, tag in ((PRIMARY, "joint", PRIMARY), ("wrong_word", "joint", "wrong_word"),
                               (PRIMARY, "null", "wrong_grid"), (PRIMARY, "cka", "cka")):
        yield tag, geom*model.condition(q, g, ranks[layout], tables[word])


def measures(mat, src, ql, gl, labels, gallery, split, canonical):
    # Preserve the original scale and tie behavior. If this guard fails the run is invalid.
    assert mat.isfinite().all() and mat.abs().max() <= 1
    ap = data.metric(mat, ql, gl, split, canonical=canonical)
    truth = labels[:, None] == gallery[None]
    own = mat.gather(1, src[:, None])
    loss = (mat > own).float() + .5*(mat == own)
    rank = loss.sum(1) + .5
    inside = (loss*truth).sum(1) + .5
    best = mat == mat.max(1, keepdim=True).values
    top = (best & truth).sum(1) / best.sum(1)
    single = torch.stack((inside, rank, top), 1)
    return torch.cat((ap, single.cpu()), 1).numpy()


@torch.inference_mode()
def run(split, commit, phase):
    data.setup()
    begin = time.monotonic()
    diagnostic = data.OUT / f"diagnose-{split}.json"
    prior = data.evaluate.read(diagnostic)
    assert prior["sources"] == diagnose.sources()
    q, g, cov, src, ql, gl, paths, cls, coverage, idx, meta, err, replay = cross.inputs(split)
    features = study.load(paths["sketch"]+paths["photo"], split)
    n = len(ql)
    refs, ref = reference.load()
    N = ref["rows"]
    assert meta["bank_sha256"] == ref["bank"]
    raw, _ = study.original.capture.capture.reference()
    words = data.word_banks()["target"]
    sizes = model.reference_sizes(raw["native"].cuda(), words)
    assert abs(float(sizes.sum()) - (N+len(sizes))) < 1e-3
    table = model.multipliers(N, sizes).float()
    flat = model.multipliers(N, sizes.mean().view(1)).float()
    bank = diagnose.model.log_evidence(N,N).exp().float().cuda()[:, None]
    tables = {PRIMARY: table, "wrong_word": table.roll(301, 1), "uniform": flat, "bank": bank}
    if phase == "pilot":
        idx = probe.pilot(paths["sketch"])
    gallery = gl.cuda()
    qlabels = ql.cuda()
    arrays = {"class_id": ql.numpy()[idx], "query_index": idx, "source_id": src.cpu().numpy()[idx]}
    summary = {}
    # Save score-independent per-image diagnostics, not embeddings or gallery statistics.
    for i in range(0,len(idx),64):
        r = idx[i:i+64]
        text, visual, _, like = cross.common.similarities(q, g, cov, r)
        geom = ((text+visual)/2)*like
        ranks = {k: diagnose.model.rank(features[k][r], features[k][n:], refs[k]) for k in reference.ROLES}
        signals = dict(counters(q["lex"][r], g["lex"], ranks, tables, geom))
        joint = features["joint"]
        signals["independent"] = signals["local"]*(joint[r] @ joint[n:].T - 1).exp()
        if i == 0:
            print("inputs", split, phase, len(idx), len(gl), float(sizes.median()), float(sizes.max()),
                  round(time.monotonic()-begin, 2), flush=True)
        for name, matrix in signals.items():
            if phase == "full" and name in ("independent", "local"):
                continue
            record = measures(matrix, src[r], ql[r], gl, qlabels[r], gallery, split, i % 4096 == 0)
            if name not in arrays:
                arrays[name] = np.empty((len(idx), record.shape[1]), dtype=record.dtype)
            arrays[name][i:i+len(r)] = record
        if i % 2048 == 0:
            print(i, round(time.monotonic()-begin, 2), flush=True)
    for name in (PRIMARY, *CONTROLS):
        if name not in arrays:
            continue
        a = arrays[name]
        summary[name] = dict(metrics=(100*a[:, :2].mean(0, dtype=float)).tolist(), misses=int((a[:, 1]==0).sum()),
                within10=int((a[:, 2]<11).sum()), all10=int((a[:, 3]<11).sum()), all1=int((a[:, 3]==1).sum()),
                top1=float(100*a[:, 4].mean(dtype=float)))
        print(name, summary[name], flush=True)
    path = data.OUT / f"{phase}-{split}.npz"
    np.savez_compressed(path, **arrays)
    data.encode.write_json(path.with_suffix(".json"), dict(split=split, phase=phase, commit=commit, sources=sources(),
        branch="research/structural-rank-evidence", device=torch.cuda.get_device_name(), queries=len(idx), photos=len(gl),
        coverage=coverage, bank=meta["bank_sha256"], reference=data.encode.sha(data.OUT/"reference.json"),
        diagnostic=data.encode.sha(diagnostic), results=summary, primary=PRIMARY, classes=cls,
        sizes=[float(v) for v in (sizes.min(), sizes.median(), sizes.max(), sizes.sum())], b1_error=err,
        replay=replay, seed=42, columns=["AP", "precision", "within_rank", "all_rank", "top1"],
        npz_sha256=data.encode.sha(path), seconds=time.monotonic()-begin))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    p.add_argument("commit")
    p.add_argument("phase", choices=("pilot", "full"))
    args = p.parse_args()
    run(args.split, args.commit, args.phase)
