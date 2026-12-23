"""Use seen-photo priors and one sketch's patch covariance to correct B1 and image geometry."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.patch_cue_coupling import capture
from experiments.query_cue_dependence import study as base
from experiments.text_visual_fusion import encode, evaluate
from tf_sbir import redraw_noise as method
from tf_sbir.single_noun import geometry
from tf_sbir.text_visual_fusion import TextQuery


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results"
SPLITS = ("sketchy_1", "sketchy_2")
SETTINGS = ("raw/half", "raw/visual", "value/half", "value/visual")


def sources(*extra):
    files = (Path(__file__), Path(method.__file__), Path(capture.__file__), Path(capture.source.__file__),
             Path(capture.source.method.__file__), *extra)
    return {**base.sources(), **{p.relative_to(ROOT).as_posix(): encode.sha(p) for p in files}}


def chunks(paths, split):
    index = {p: i for i, p in enumerate(paths)}
    assert len(index) == len(paths)
    ready = evaluate.read(base.CACHE / split / "ready.json")
    seen = set()
    for n in range(ready["through_chunk"]):
        names = evaluate.read(base.CACHE / f"chunk-{n:04}.json")
        pairs = [(j, index[p]) for j, p in enumerate(names) if p in index]
        if not pairs:
            continue
        values = torch.load(capture.DEST / f"{n:04}.pt", mmap=True, weights_only=True)
        kept = values["positions"]
        assert tuple(values["signature"]) == (encode.rows_digest([names[k] for k in kept]), capture.signature())
        pos = {v: i for i, v in enumerate(kept)}
        exact = torch.load(capture.EXACT / f"{n:04}.pt", mmap=True, weights_only=True)
        assert tuple(exact["signature"]) == (encode.rows_digest(names), capture.source.signature())
        for i in range(0, len(pairs), 40):
            src, dst = map(list, zip(*pairs[i:i + 40]))
            assert seen.isdisjoint(dst)
            seen.update(dst)
            local = {k: exact["fields"][k][src].cuda().float() for k in ("mass", "variation", "directions", "value_control_mix")}
            yield dst, values["values"][[pos[k] for k in src]].cuda(), local
    assert len(seen) == len(paths)


def select():
    inputs = [OUT / f"pilot-{s}.json" for s in SPLITS]
    runs = [evaluate.read(f) for f in inputs]
    assert all(r["sources"] == sources() for r in runs)
    average = {s: {v: np.mean([r["scores"][v + "/shared/" + s] for r in runs], axis=0).tolist()
                   for v in ("location", "mean")} for s in SETTINGS}
    chosen = {k: max(a, key=lambda v: tuple(a[v])) for k, a in average.items()}
    encode.write_json(OUT / "shortlist.json", {"chosen": chosen, "means": average, "sources": sources(),
                                               "pilot_sha256": [encode.sha(f) for f in inputs]})
    print(chosen, flush=True)


@torch.inference_mode()
def run(split, phase):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = time.monotonic()
    OUT.mkdir(exist_ok=True)
    chosen = {}
    if phase == "full":
        spec = evaluate.read(OUT / "shortlist.json")
        assert spec["sources"] == sources()
        chosen = spec["chosen"]
    q, g, ql, gl, paths, classes, coverage, idx, meta, err = base.prepare(split, phase, 601, 10)
    original, _, _, _, _, _, _ = evaluate.load_split(base.CACHE, split)
    patch = original["patch"][idx]
    assert (original["native"][idx] - q["u"]).abs().max() == 0
    del original
    mem = torch.load(base.REF / "anchors.pt", weights_only=True, mmap=True)
    mu, wu, iu = geometry(mem["native"])
    mv, wv, _ = geometry(mem["patch"])
    yu = (q["u"] - mu) @ wu
    yv = (patch - mv) @ wv
    assert (F.normalize(yv, dim=1) - q["v"]).abs().max() < 2e-6
    atom = TextQuery(ROOT / "baselines/text601_k8_sum/constants.pt")
    archived = base.historical()
    raw_bank = torch.load(ROOT / "baselines/text601_k8_sum/raw-text-bank.pt", map_location="cuda", weights_only=True)
    words = F.normalize(raw_bank["source"].float(), dim=1)
    mk, pk = (200, 200) if split == "sketchy_2" else (0, 100)
    results, angles = {}, {}
    tested = 0
    for dst, parts, local in chunks([paths["sketch"][j] for j in idx], split):
        mass, total = local["mass"], local["variation"]
        dirs = F.normalize(parts, dim=2)
        original_text = q["b1_dual"][dst] @ g["h"].T
        original_visual = q["v"][dst] @ g["v"].T
        def score(name, value):
            cpu = value.cpu()
            vals = evaluate.batched_metrics(cpu, ql[dst], gl, mk, pk)
            if tested == 0 or (tested + len(dst)) // 1024 > tested // 1024:
                ref = evaluate.evaluate_batch([(cpu[0], ql[dst[0]])], gl, mk, pk)
                assert (ref[0] - vals[0]).abs().max() < 1e-6
            if name not in results:
                results[name] = torch.empty((len(ql), 2))
            results[name][dst] = vals
        baseline_p = {"raw": q["p"][dst], "value": local["value_control_mix"]}
        for family, p in baseline_p.items():
            w = p @ g["p"].T
            score("base/" + family + "/half", w * .5 * (original_text + original_visual))
            score("base/" + family + "/visual", w * original_visual)
        for scale in ("location", "mean"):
            settings = [s for s in SETTINGS if phase == "pilot" or chosen[s] == scale]
            if not settings:
                continue
            hu, hv = method.patch_factors(parts, local["directions"], mass, total, wu, wv, scale)
            modes = ("shared", "separate") if phase == "pilot" else ("shared", "separate", "flipped", "shuffled")
            for mode in modes:
                xu, xv = method.condition(yu[dst], yv[dst], hu, hv, mode)
                native = F.normalize(mu + xu @ iu, dim=1)
                corrected_visual = F.normalize(xv, dim=1)
                b1 = archived(atom, native, 601, 10)
                text = F.normalize(b1 @ iu, dim=1) @ g["h"].T
                visual = corrected_visual @ g["v"].T
                p = method.lexical(native, dirs, mass, total, words)
                angles_key = scale + "/" + mode
                if angles_key not in angles:
                    angles[angles_key] = torch.empty((len(ql), 2))
                angles[angles_key][dst] = torch.stack(((native * q["u"][dst]).sum(1),
                                         (corrected_visual * q["v"][dst]).sum(1)), 1).cpu()
                for setting in settings:
                    family, geom = setting.split("/")
                    w = p[family] @ g["p"].T
                    combined = visual if geom == "visual" else .5 * (visual + text)
                    score(scale + "/" + mode + "/" + setting, w * combined)
                    if phase == "full" and mode == "shared" and geom == "half":
                        unchanged_gate = baseline_p[family] @ g["p"].T
                        score(scale + "/visual_only/" + setting, unchanged_gate * .5 * (original_text + visual))
                        score(scale + "/lexical_only/" + setting, w * .5 * (text + original_visual))
        if tested == 0 or (tested + len(dst)) // 4096 > tested // 4096:
            print(split, phase, tested, flush=True)
        tested += len(dst)
    assert tested == len(ql)
    arr = {n: a.numpy() for n, a in results.items()}
    f = OUT / f"{phase}-{split}.npz"
    np.savez_compressed(f, **arr, **{"cos/" + k: v.numpy() for k, v in angles.items()}, class_id=ql.numpy(), query_index=idx)
    vals = {k: (100 * a.mean(0, dtype=np.float64)).tolist() for k, a in arr.items()}
    intervals = {}
    for setting, scale in chosen.items():
        test = scale + "/shared/" + setting
        for control in ("base/" + setting, *(scale + "/" + name + "/" + setting for name in ("flipped", "shuffled", "separate"))):
            intervals[test + "_vs_" + control] = base.ci(arr[test][:, 0], arr[control][:, 0], ql.numpy())
    encode.write_json(f.with_suffix(".json"), {"phase": phase, "split": split, "sources": sources(), "scores": vals,
            "queries": len(ql), "photos": len(gl), "coverage": coverage, "classes": classes, "bank": meta["bank_sha256"],
            "seed": 42, "anchors": 4096, "b1_replay_error": err, "choices": chosen, "paired_95ci": intervals,
            "median_cosines": {k: v.median(0).values.tolist() for k, v in angles.items()},
            "npz_sha256": encode.sha(f), "hardware": torch.cuda.get_device_name(), "seconds": time.monotonic() - started})
    print(split, sorted([(round(v[0], 4), k) for k, v in vals.items()], reverse=True)[:7], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shortlist", action="store_true")
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    args = parser.parse_args()
    if args.shortlist:
        select()
    else:
        run(args.split, args.phase)
