"""Hold the sketch's two marginals fixed and vary where a photo's two cues receive support."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.patch_cue_coupling import capture
from experiments.query_cue_dependence import study as base
from experiments.text_visual_fusion import encode, evaluate
from tf_sbir import patch_cue_coupling as method
from tf_sbir.single_noun import geometry


ROOT = capture.ROOT
OUT = ROOT / "results"
SPLITS = ("sketchy_1", "sketchy_2")
MODES = ("same", "opposite", "replace_diagonal")
READOUTS = ("tensor", "cosine")


def sources():
    paths = (Path(__file__), Path(capture.__file__), Path(capture.source.__file__),
             Path(capture.source.method.__file__), Path(method.__file__))
    return {**base.sources(), **{p.relative_to(ROOT).as_posix(): encode.sha(p) for p in paths}}


def rows(paths, through):
    positions = defaultdict(list)
    for i, p in enumerate(paths):
        positions[p].append(i)
    covered = set()
    for n in range(through):
        names = evaluate.read(base.CACHE / f"chunk-{n:04}.json")
        matches = [(s, i) for s, p in enumerate(names) for i in positions.get(p, ())]
        if not matches:
            continue
        f = capture.DEST / f"{n:04}.pt"
        deadline = time.monotonic() + 900
        while not f.exists() and time.monotonic() < deadline:
            time.sleep(1)
        cap = torch.load(f, mmap=True, weights_only=True)
        names_used = [names[s] for s in cap["positions"]]
        assert tuple(cap["signature"]) == (encode.rows_digest(names_used), capture.signature())
        lookup = {s: j for j, s in enumerate(cap["positions"])}
        exact = torch.load(capture.EXACT / f"{n:04}.pt", mmap=True, weights_only=True)
        assert tuple(exact["signature"]) == (encode.rows_digest(names), capture.source.signature())
        common = torch.load(base.CACHE / "features" / f"{n:04}.pt", mmap=True, weights_only=True)
        for offset in range(0, len(matches), 12):
            src, dst = map(list, zip(*matches[offset:offset + 12]))
            assert covered.isdisjoint(dst)
            covered.update(dst)
            v = cap["values"][[lookup[s] for s in src]].cuda()
            a = {k: exact["fields"][k][src].cuda() for k in ("mass", "variation", "value_control_mix")}
            yield dst, v, a, common["fields"]["patch"][src].cuda()
    assert len(covered) == len(paths)


def select():
    inputs = [OUT / f"pilot-{s}.json" for s in SPLITS]
    studies = [evaluate.read(f) for f in inputs]
    assert all(s["sources"] == sources() for s in studies)
    mean = {f"{mode}/{read}/{geo}": np.mean([s["scores"][f"{mode}/{read}/{geo}"] for s in studies], axis=0).tolist()
            for mode in MODES for read in READOUTS for geo in ("half", "visual")}
    selected = {g: max([n for n in mean if n.endswith("/" + g)], key=lambda n: tuple(mean[n])) for g in ("half", "visual")}
    encode.write_json(OUT / "shortlist.json", {"candidates": selected, "scores": mean, "sources": sources(),
                                               "inputs": [encode.sha(f) for f in inputs]})
    print(selected, flush=True)


@torch.inference_mode()
def run(split, phase):
    started = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    candidates = {}
    if phase == "full":
        choice = evaluate.read(OUT / "shortlist.json")
        assert choice["sources"] == sources()
        candidates = choice["candidates"]
    q, g, ql, gl, paths, classes, coverage, idx, meta, b1err = base.prepare(split, phase, 601, 10)
    memory = torch.load(base.REF / "anchors.pt", weights_only=True, mmap=True)
    mu, transform, _ = geometry(memory["patch"])
    bank = torch.load(ROOT / "baselines/text601_k8_sum/raw-text-bank.pt", map_location="cuda", weights_only=True)
    words = F.normalize(bank["source"].float(), dim=1)
    through = evaluate.read(base.CACHE / split / "ready.json")["through_chunk"]
    selected_paths = [paths["sketch"][i] for i in idx]
    counters = {"p_replay": 0., "visual_replay": 0., "max_divisor": 1., "rescaled_queries": 0}
    out = {}
    concentration = torch.empty((len(ql), 4))
    mk, pk = (200, 200) if split == "sketchy_2" else (0, 100)
    done = 0
    for dst, parts, raw, patch in rows(selected_paths, through):
        mass = raw["mass"]
        p, b = method.components(q["u"][dst], patch, q["v"][dst], parts, mass, raw["variation"], words, mu, transform)
        mean_p = (mass[:, :, None] * p).sum(1)
        err = float((mean_p - raw["value_control_mix"]).abs().max())
        verr = float((parts.sum(1) - patch).abs().max())
        assert err < 8e-5 and verr < 1e-5, (err, verr)
        counters["p_replay"] = max(counters["p_replay"], err)
        counters["visual_replay"] = max(counters["visual_replay"], verr)
        couplings, overlap = method.coupled_parts(b, mass)
        lexical_gram = p @ p.transpose(1, 2)
        bounds = []
        for local in couplings.values():
            gram = local @ local.transpose(1, 2)
            bounds.append((lexical_gram * gram).sum((1, 2)).clamp_min(0).sqrt())
        divisor = torch.stack(bounds).amax(0).clamp_min(1.)[:, None]
        counters["rescaled_queries"] += int((divisor > 1).sum())
        counters["max_divisor"] = max(counters["max_divisor"], float(divisor.max()))
        concentration[dst] = torch.stack((mass.square().sum(1), mass.amax(1), overlap, divisor[:, 0]), 1).cpu()
        wj = p @ g["p"].T
        word = mean_p @ g["p"].T
        vis = q["v"][dst] @ g["v"].T
        text = q["b1_dual"][dst] @ g["h"].T
        old_word = q["p"][dst] @ g["p"].T
        mats = {"native/half": old_word * .5 * (text + vis), "native/visual": old_word * vis,
                "independent/half": word * .5 * (text + vis), "independent/visual": word * vis,
                "word_only": word, "visual_only": vis}
        for mode in (*MODES, "shuffled"):
            for read in READOUTS:
                settings = [geo for geo in ("half", "visual") if phase == "pilot" or candidates[geo].split("/")[1] == read]
                if not settings:
                    continue
                local = method.geometry(wj, couplings[mode], g["v"], word, cosine=read == "cosine")
                for geo in settings:
                    mats[f"{mode}/{read}/{geo}"] = local if geo == "visual" else .5 * (word * text + local)
        for name, value in mats.items():
            value = (value / divisor).cpu()
            assert value.abs().max() < 1 + 1e-5
            scores = evaluate.batched_metrics(value, ql[dst], gl, mk, pk)
            if done == 0 or done // 1024 < (done + len(dst)) // 1024:
                ref = evaluate.evaluate_batch([(value[0], ql[dst[0]])], gl, mk, pk)
                assert (scores[0] - ref[0]).abs().max() < 1e-6
            if name not in out:
                out[name] = torch.empty((len(ql), 2))
            out[name][dst] = scores
        if done // 2048 < (done + len(dst)) // 2048 or done == 0:
            print(split, phase, done, counters, flush=True)
        done += len(dst)
    assert done == len(ql)
    arrays = {n: v.numpy() for n, v in out.items()}
    file = OUT / f"{phase}-{split}.npz"
    np.savez_compressed(file, **arrays, query_index=idx, class_id=ql.numpy(), patch_mass=concentration.numpy())
    values = {n: (100 * a.mean(0, dtype=np.float64)).tolist() for n, a in arrays.items()}
    intervals = {}
    for n in candidates.values():
        mode, read, geo = n.split("/")
        for ctrl in ("independent/" + geo, "shuffled/" + read + "/" + geo):
            intervals[n + "_vs_" + ctrl] = base.ci(arrays[n][:, 0], arrays[ctrl][:, 0], ql.numpy())
    encode.write_json(file.with_suffix(".json"), {"split": split, "phase": phase, "scores": values, "sources": sources(),
            "queries": len(ql), "photos": len(gl), "classes": classes, "coverage": coverage, "bank": meta["bank_sha256"],
            "seed": 42, "anchors": 4096, "hardware": torch.cuda.get_device_name(), "seconds": time.monotonic() - started,
            "b1_replay_error": b1err, "replay": counters, "paired_95ci": intervals, "npz_sha256": encode.sha(file),
            "patch_mass_medians": concentration.median(0).values.tolist(), "candidates": candidates})
    print(split, sorted([(round(v[0], 4), n) for n, v in values.items()], reverse=True)[:8], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shortlist", action="store_true")
    p.add_argument("--split", choices=SPLITS)
    p.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    args = p.parse_args()
    if args.shortlist:
        select()
    else:
        run(args.split, args.phase)
