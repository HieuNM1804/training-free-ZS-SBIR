"""Test partial reconstruction of target photo geometry and compare it with angle-matched changes."""

import argparse
from pathlib import Path
import re
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.patch_evidence_cancellation import capture
from experiments.query_cue_dependence import study as base
from experiments.text_visual_fusion import encode, evaluate
from tf_sbir import conditional_response, semantic_photo_completion as model
from tf_sbir.single_noun import geometry


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results"
SPLITS = ("sketchy_1", "sketchy_2")
EXACT = Path("/kaggle/working/patch-evidence-cancellation/local-evidence")
WIDTHS = (8, 16, 32)
MODES = ("replace", "rotate", "reliable")


def sources():
    files = (Path(__file__), Path(model.__file__), Path(conditional_response.__file__),
             Path(capture.__file__), Path(capture.method.__file__))
    return {**base.sources(), **{p.relative_to(ROOT).as_posix(): encode.sha(p) for p in files}}


def patches(paths, split):
    pos = {p: i for i, p in enumerate(paths)}
    assert len(pos) == len(paths)
    seen = set()
    through = evaluate.read(base.CACHE / split / "ready.json")["through_chunk"]
    for n in range(through):
        names = evaluate.read(base.CACHE / f"chunk-{n:04}.json")
        pairs = [(j, pos[p]) for j, p in enumerate(names) if p in pos]
        if not pairs:
            continue
        pack = torch.load(EXACT / f"{n:04}.pt", mmap=True, weights_only=True)
        assert tuple(pack["signature"]) == (encode.rows_digest(names), capture.signature())
        for off in range(0, len(pairs), 48):
            src, dst = map(list, zip(*pairs[off:off + 48]))
            assert seen.isdisjoint(dst)
            seen.update(dst)
            yield dst, {k: pack["fields"][k][src].cuda().float() for k in ("directions", "mass", "variation", "value_control_mix")}
    assert len(seen) == len(paths)


def select():
    ins = [OUT / f"pilot-{s}.json" for s in SPLITS]
    records = [evaluate.read(f) for f in ins]
    assert all(r["sources"] == sources() for r in records)
    vals = {t: {f"{t}/{k}/{m}": np.mean([r["scores"][f"{t}/{k}/{m}"] for r in records], axis=0).tolist()
               for k in WIDTHS for m in MODES} for t in ("b1", "word")}
    best = {t: max(v, key=lambda n: tuple(v[n])) for t, v in vals.items()}
    encode.write_json(OUT / "shortlist.json", {"sources": sources(), "chosen": best, "means": vals,
                      "inputs": [encode.sha(f) for f in ins]})
    print(best, flush=True)


@torch.inference_mode()
def run(split, phase):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUT.mkdir(exist_ok=True)
    chosen = {}
    if phase == "full":
        decision = evaluate.read(OUT / "shortlist.json")
        assert decision["sources"] == sources()
        chosen = decision["chosen"]
    q, g, ql, gl, paths, classes, coverage, idx, meta, b1err = base.prepare(split, phase, 601, 10)
    mem = torch.load(base.REF / "anchors.pt", mmap=True, weights_only=True)
    u, v = mem["native"].cuda(), mem["patch"].cuda()
    bank = torch.load(ROOT / "baselines/text601_k8_sum/raw-text-bank.pt", map_location="cuda", weights_only=True)
    _, white, _ = geometry(mem["native"])
    operator = model.PhotoCoordinates(u, v, F.normalize(bank["source"].float()), F.normalize(bank["target"].float()), white)
    qpaths = [paths["sketch"][j] for j in idx]
    modes = set(int(n.split("/")[1]) for n in chosen.values()) if chosen else set(WIDTHS)
    result, vectors = {}, {}
    mk, pk = (200, 200) if split == "sketchy_2" else (0, 100)
    done = 0
    for dst, local in patches(qpaths, split):
        visual = q["v"][dst]
        lexical = local["value_control_mix"] @ g["p"].T
        text = q["b1_dual"][dst] @ g["h"].T
        def score(name, feature, save=False):
            cos = feature @ g["v"].T
            value = (lexical * .5 * (text + cos)).cpu()
            metric = evaluate.batched_metrics(value, ql[dst], gl, mk, pk)
            if done == 0 or (done + len(dst)) // 1024 > done // 1024:
                ref = evaluate.evaluate_batch([(value[0], ql[dst[0]])], gl, mk, pk)
                assert (metric[0] - ref[0]).abs().max() < 1e-6
            if name not in result:
                result[name] = torch.empty((len(ql), 2))
            result[name][dst] = metric
            if phase == "full" and save:
                if name not in vectors:
                    vectors[name] = torch.empty_like(q["v"])
                vectors[name][dst] = feature
        score("base", visual, True)
        target = operator.targets(q["b1_dual"][dst], local["value_control_mix"])
        for k in sorted(modes):
            ids = q["b1_p"][dst].topk(k, dim=1).indices
            basis, reliability = operator.axes(ids, local["variation"][:, None, None] * local["directions"], local["mass"])
            for source in ("b1", "word"):
                if chosen and int(chosen[source].split("/")[1]) != k:
                    continue
                prefix = f"{source}/{k}/"
                changed = operator.repair(visual, target[source], basis, reliability)
                for key in MODES:
                    score(prefix + key, changed[key], True)
                if chosen:
                    mode = chosen[source].split("/")[2]
                    wrong = operator.repair(visual, target[source + "_wrong"], basis, reliability)[mode]
                    score(prefix + "wrong", wrong, True)
                    score(prefix + "matched_angle", model.matched_angle(visual, changed[mode], target[source + "_wrong"]), True)
                    score(prefix + "whole", F.normalize(target[source], dim=1), True)
                    score(prefix + "erase", changed["erase"], True)
        if done == 0 or (done + len(dst)) // 4096 > done // 4096:
            print(split, phase, done, flush=True)
        done += len(dst)
    assert done == len(ql)
    # Completed retrieval predictions are now compared with each drawing's true source photo.
    diagnostic = {}
    if phase == "full":
        filenames = {}
        for i, p in enumerate(paths["photo"]):
            f = Path(p)
            filenames.setdefault((f.parent.name, f.stem), []).append(i)
        groups = [filenames[(Path(p).parent.name, re.sub(r"-[0-9]+$", "", Path(p).stem))] for p in qpaths]
        width = max(map(len, groups))
        ids = torch.zeros((len(ql), width), dtype=torch.long)
        valid = torch.zeros_like(ids, dtype=torch.bool)
        for i, group in enumerate(groups):
            ids[i, :len(group)], valid[i, :len(group)] = torch.tensor(group), True
        true_photo = F.normalize((g["v"][ids.cuda()] * valid.cuda()[:, :, None]).sum(1), dim=1)
        for name, pred in vectors.items():
            diagnostic[name] = torch.stack(((pred * true_photo).sum(1), (pred * q["v"]).sum(1)), 1).cpu().numpy()
    arr = {n: a.numpy() for n, a in result.items()}
    f = OUT / f"{phase}-{split}.npz"
    np.savez_compressed(f, **arr, **{"photo/" + n: a for n, a in diagnostic.items()}, query_index=idx, class_id=ql.numpy())
    scores = {n: (100 * a.mean(0, dtype=np.float64)).tolist() for n, a in arr.items()}
    ci = {}
    for tag in chosen.values():
        prefix = tag.rsplit("/", 1)[0]
        for control in ("base", prefix + "/matched_angle", prefix + "/wrong"):
            ci[tag + "_vs_" + control] = base.ci(arr[tag][:, 0], arr[control][:, 0], ql.numpy())
    encode.write_json(f.with_suffix(".json"), {"split": split, "phase": phase, "scores": scores, "sources": sources(),
                      "queries": len(ql), "photos": len(gl), "coverage": coverage, "classes": classes, "bank": meta["bank_sha256"],
                      "seed": 42, "anchors": 4096, "hardware": torch.cuda.get_device_name(), "npz_sha256": encode.sha(f),
                      "choices": chosen, "paired_95ci": ci, "photo_cosines": {n: a.mean(0, dtype=np.float64).tolist() for n, a in diagnostic.items()},
                      "frame_isometry_error": operator.frame.isometry_error, "b1_replay_error": b1err,
                      "seconds": time.monotonic() - start})
    print(split, sorted([(round(v[0], 4), n) for n, v in scores.items()], reverse=True)[:7], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shortlist", action="store_true")
    p.add_argument("--split", choices=SPLITS)
    p.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    a = p.parse_args()
    if a.shortlist:
        select()
    else:
        run(a.split, a.phase)
