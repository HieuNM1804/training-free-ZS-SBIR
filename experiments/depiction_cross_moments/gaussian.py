"""Use the same probability model as the held-out redraw experiment to compare a sketch and a photo."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch

from experiments.depiction_cross_moments import capture, study
from experiments.query_cue_dependence import study as base
from experiments.text_visual_fusion import encode, evaluate


DIM = 16
MODES = ("joint", "correlation")
SCALES = ("mean", "location")


def sources():
    return {**study.sources(), Path(__file__).relative_to(study.ROOT).as_posix(): encode.sha(__file__)}


def codes(fields, scale, controls):
    # The identity is the prior in the fixed seen-photo coordinates.
    u, v, c, w = (fields[scale + "_" + k][:, :DIM, :DIM].double() for k in ("uu", "vv", "cross", "shuffled"))
    eye = torch.eye(DIM, dtype=torch.float64).expand(len(c), -1, -1)
    u, v = eye + u, eye + v
    def inverse_root(a):
        z, p = torch.linalg.eigh(a)
        assert z.min() > .95
        return (p * z.rsqrt()[:, None]) @ p.transpose(1, 2)
    iu, iv = inverse_root(u), inverse_root(v)
    def block(a, b, cross):
        return torch.cat((torch.cat((a, cross), 2), torch.cat((cross.transpose(1, 2), b), 2)), 1)
    mats = {"joint": block(u, v, c), "correlation": block(eye, eye, iu @ c @ iv),
            "marginal": block(u, v, torch.zeros_like(c))}
    if controls:
        mats.update({"wrong_joint": block(u, v, w), "flipped_joint": block(u, v, -c),
                     "wrong_correlation": block(eye, eye, iu @ w @ iv), "flipped_correlation": block(eye, eye, -(iu @ c @ iv))})
    out = {}
    for key, a in mats.items():
        factor = torch.linalg.cholesky(a)
        out[key] = (a.flatten(1).float(), torch.cholesky_inverse(factor).flatten(1).float(),
                    (2 * factor.diagonal(dim1=1, dim2=2).log().sum(1, keepdim=True)).float())
    return out


def archive(paths, split, scale, controls, bank):
    by = {p: i for i, p in enumerate(paths)}
    seen = set()
    target = {}
    through = evaluate.read(base.CACHE / split / "ready.json")["through_chunk"]
    sig = capture.signature()
    for n in range(through):
        names = evaluate.read(base.CACHE / f"chunk-{n:04}.json")
        if not any(p in by for p in names):
            continue
        pack = torch.load(capture.DEST / f"{n:04}.pt", mmap=True, weights_only=True)
        rows = [names[j] for j in pack["positions"]]
        assert tuple(pack["signature"]) == (encode.rows_digest(rows), sig, bank)
        pairs = [(j, by[p]) for j, p in enumerate(rows) if p in by]
        for i in range(0, len(pairs), 96):
            src, dst = map(list, zip(*pairs[i:i + 96]))
            assert seen.isdisjoint(dst)
            seen.update(dst)
            values = codes({k: v[src] for k, v in pack["fields"].items() if k.startswith(scale + "_")}, scale, controls)
            for k, attrs in values.items():
                if k not in target:
                    target[k] = [torch.empty((len(paths), a.shape[1]), device="cuda") for a in attrs]
                for j, a in enumerate(attrs):
                    target[k][j][dst] = a.cuda()
    assert len(seen) == len(paths)
    return target


def divergence(qinv, qdet, gallery, gdet):
    value = .5 * (qinv @ gallery.T - 2 * DIM + qdet - gdet.T)
    assert float(value.min()) > -.003, float(value.min())
    return value.clamp_min(0)


def select():
    files = [study.OUT / f"density-pilot-{s}.json" for s in study.SPLITS]
    rs = [evaluate.read(f) for f in files]
    assert all(r["sources"] == sources() for r in rs)
    vals = {mode: {scale: np.mean([r["scores"][scale + "/" + mode + "/with_base"] for r in rs], axis=0).tolist()
                   for scale in SCALES} for mode in MODES}
    chosen = {mode: max(a, key=lambda k: tuple(a[k])) for mode, a in vals.items()}
    encode.write_json(study.OUT / "density-shortlist.json", {"sources": sources(), "chosen": chosen, "means": vals,
                      "pilot_sha256": [encode.sha(f) for f in files]})
    print(chosen, flush=True)


@torch.inference_mode()
def run(split, phase):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    chosen = {}
    if phase == "full":
        record = evaluate.read(study.OUT / "density-shortlist.json")
        assert record["sources"] == sources()
        chosen = record["chosen"]
    q, g, ql, gl, paths, classes, coverage, idx, meta, err = base.prepare(split, phase, 601, 10)
    qpaths = [paths["sketch"][j] for j in idx]
    through = evaluate.read(base.CACHE / split / "ready.json")["through_chunk"]
    p = study.spatial_gate(qpaths, through)
    hist = defaultdict(list)
    summary = defaultdict(list)
    mk, pk = (200, 200) if split == "sketchy_2" else (0, 100)
    for s, scale in enumerate(SCALES):
        if chosen and scale not in chosen.values():
            continue
        nq = len(ql)
        reps = archive(qpaths + paths["photo"], split, scale, phase == "full", meta["bank_sha256"])
        for i in range(0, nq, 64):
            sl = slice(i, i + 64)
            word = p[sl] @ g["p"].T
            visual = q["v"][sl] @ g["v"].T
            text = q["b1_dual"][sl] @ g["h"].T
            original = word * .5 * (text + visual)
            def keep(tag, matrix):
                cpu = matrix.cpu()
                vals = evaluate.batched_metrics(cpu, ql[sl], gl, mk, pk)
                if i % 2048 == 0:
                    ref = evaluate.evaluate_batch(list(zip(cpu, ql[sl], strict=True)), gl, mk, pk)
                    assert (ref - vals).abs().max() < 1e-6
                hist[tag].append(vals)
            if not chosen and s == 0 or chosen and scale == next(x for x in SCALES if x in chosen.values()):
                keep("base", original)
            modes = [m for m in MODES if not chosen or chosen[m] == scale]
            for mode in [*modes, "marginal"]:
                _, qi, qld = reps[mode]
                targets = [mode] if mode == "marginal" or phase == "pilot" else [mode, "wrong_" + mode, "flipped_" + mode]
                for target in targets:
                    gc, _, gld = reps[target]
                    div = divergence(qi[:nq][sl], qld[:nq][sl], gc[nq:], gld[nq:])
                    likelihood = (-div).exp()
                    name = scale + "/" + target
                    keep(name + "/with_base", original * likelihood)
                    if phase == "full" and target == mode:
                        keep(name + "/per_coordinate", original * (-div / (2 * DIM)).exp())
                        keep(name + "/only", likelihood)
                        if i % 1024 == 0:
                            summary[name].append(float(div.median()))
        del reps
        print(split, phase, scale, round(time.monotonic() - start, 1), flush=True)
    arr = {n: torch.cat(v).numpy() for n, v in hist.items()}
    assert all(len(v) == len(ql) for v in arr.values())
    file = study.OUT / f"density-{phase}-{split}.npz"
    np.savez_compressed(file, **arr, query_index=idx, class_id=ql.numpy())
    scores = {n: (100 * v.mean(0, dtype=np.float64)).tolist() for n, v in arr.items()}
    ci = {}
    for mode, scale in chosen.items():
        test = scale + "/" + mode + "/with_base"
        for control in ("base", scale + "/marginal/with_base", scale + "/wrong_" + mode + "/with_base", scale + "/flipped_" + mode + "/with_base"):
            ci[test + "_vs_" + control] = base.ci(arr[test][:, 0], arr[control][:, 0], ql.numpy())
    encode.write_json(file.with_suffix(".json"), {"split": split, "phase": phase, "sources": sources(), "scores": scores,
                    "queries": len(ql), "photos": len(gl), "coverage": coverage, "classes": classes, "bank": meta["bank_sha256"],
                    "seed": 42, "anchors": 4096, "hardware": torch.cuda.get_device_name(), "npz_sha256": encode.sha(file),
                    "choices": chosen, "paired_95ci": ci, "batch_median_kl": dict(summary), "b1_replay_error": err,
                    "seconds": time.monotonic() - start})
    print(split, sorted([(round(v[0], 4), n) for n, v in scores.items()], reverse=True)[:5], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shortlist", action="store_true")
    parser.add_argument("--split", choices=study.SPLITS)
    parser.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    a = parser.parse_args()
    if a.shortlist:
        select()
    else:
        run(a.split, a.phase)
