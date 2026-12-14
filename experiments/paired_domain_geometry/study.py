"""Diagnose the source-photo ranking at each intermediate CLIP state on complete Sketchy splits."""

import argparse
from pathlib import Path
import re
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.paired_domain_geometry import capture
from tf_sbir import paired_domain_geometry as model
from tf_sbir.single_noun import NounMatch


data = capture.data
CACHE = capture.CACHE
SINGLES = ("source_similarity", "same_similarity", "other_similarity", "own_win",
           "own_top1", "own_top10", "own_rank", "category_top1", "shift_own_win", "shift_category_top1")
SAVE = ("native", "patch", "delivery", "b1", "mlp09", "mlp11", "attention12", "mlp12", "ln_post")


def sources():
    return {**capture.signature(), **capture.common.sources(Path(__file__), Path(model.__file__))}


def load(split, paths):
    first = data.evaluate.read(CACHE / "seen/ready.json")["through_chunk"]
    end = data.evaluate.read(CACHE / split / "ready.json")["through_chunk"]
    found = set()
    features = {}
    mapping = {path: j for j, path in enumerate(paths)}
    assert len(mapping) == len(paths)
    sig = capture.signature()
    bank = data.evaluate.read(data.base.REF / "anchors.json")["bank_sha256"]
    for i in range(first, end):
        names = data.evaluate.read(CACHE / f"chunk-{i:04}.json")
        pairs = [(j, mapping[p]) for j, p in enumerate(names) if p in mapping]
        if not pairs:
            continue
        pack = torch.load(capture.TRACE / f"{i:04}.pt", weights_only=True, mmap=True)
        assert pack["signature"] == (data.encode.rows_digest(names), sig, bank)
        src, dst = map(list, zip(*pairs))
        assert found.isdisjoint(dst)
        found.update(dst)
        for name, v in pack["fields"].items():
            if name not in features:
                features[name] = torch.empty((len(paths), *v.shape[1:]), device="cuda", dtype=v.dtype)
            features[name][dst] = v[src].cuda()
    assert len(found) == len(paths)
    return features


def match(paths, ql, gl):
    keys = [(Path(p).parent.name, Path(p).stem) for p in paths["photo"]]
    position = {k: i for i, k in enumerate(keys)}
    assert len(position) == len(keys)
    src = torch.tensor([position[Path(p).parent.name, re.sub(r"-[0-9]+$", "", Path(p).stem)]
                        for p in paths["sketch"]])
    assert torch.equal(gl[src], ql)
    return src.cuda()


def singles(score, src, ql, gl, offset, batch=256):
    values = []
    for i in range(0, len(src), batch):
        sl = slice(i, i+batch)
        s = score[sl]
        same = ql[sl, None] == gl[None]
        real = s.gather(1, src[sl, None])
        n = same.sum(1) - 1
        assert (n > 0).all()
        # Rank is a midrank among all same-class files. Do not collapse duplicates.
        errors = (model.win(s - real) * same).sum(1) - .5
        own = 1. - errors / n
        h = s - offset
        alt = 1. - ((model.win(h - h.gather(1, src[sl, None])) * same).sum(1) - .5)/n

        def correct(x):
            # Give a tie the fraction of correct files among all tied top files.
            top = x == x.max(1, keepdim=True).values
            return (same & top).sum(1) / top.sum(1)

        means = ((s * same).sum(1) - real[:, 0]) / n, (s * ~same).sum(1) / (~same).sum(1)
        values.append(torch.stack([real[:, 0], *means, own, errors == 0, errors < 10, errors+1,
                                   correct(s), alt, correct(h)], 1))
    return torch.cat(values)


def evaluate(q, g, src, ql, gl):
    assert torch.isfinite(q).all() and torch.isfinite(g).all()
    assert (q.norm(dim=1)-1).abs().max() < 1e-4 and (g.norm(dim=1)-1).abs().max() < 1e-4
    # The shift uses source identities and is computed AFTER the real score.
    score = q @ g.T
    shift = (q - g[src]).mean(0)
    offset = g @ shift
    per_row = singles(score, src, ql, gl, offset)
    pairs, size = model.analyze(score[:, src], src, ql, offset[src])
    total = (pairs * size[..., None]).sum(0) / size.sum(0)[:, None]
    table = {k: dict(zip(model.COLUMNS, vals, strict=True))
             for k, vals in zip(("within", "across"), total.tolist(), strict=True)}
    table["single"] = dict(zip(SINGLES, per_row.double().mean(0).tolist(), strict=True))
    table["source_mean_gap"] = float(shift.norm())
    table["full_mean_gap"] = float((q.mean(0)-g.mean(0)).norm())
    return table, per_row, pairs, size


def views(trace, v, q, g, memory):
    n = len(q["native"])
    for i in range(1, 25):
        tag = ("attention" if i % 2 else "mlp") + f"{(i+1)//2:02}"
        z = trace["states"][:, i]
        z = F.normalize(z - z.mean(1, keepdim=True))
        yield tag, z[:n], z[n:]
    for i in range(12):
        x = trace["patches"][:, i]
        z = F.normalize(x - x.mean(1, keepdim=True))
        yield f"mean_patch{i:02}", z[:n], z[n:]
    z = v.ln_post(trace["states"][:, -1])
    original = torch.cat([q["native"], g["native"]])
    err = float((F.normalize(z @ v.proj) - original).abs().max())
    print("native replay", err, flush=True)
    assert err < 6e-5
    z = F.normalize(z)
    yield "ln_post", z[:n], z[n:]
    for tag in ("native", "patch", "delivery"):
        yield tag, q[tag], g[tag]
    yield "b1", data.base.historical()(memory.b1, q["native"], 601, 30.), g["native"]


@torch.inference_mode()
def run(split, commit):
    data.setup()
    start = time.monotonic()
    q, g, ql, gl, paths, cls, coverage = data.evaluate.load_split(CACHE, split)
    src = match(paths, ql, gl)
    ql, gl = ql.cuda(), gl.cuda()
    ref, bank = capture.capture.reference()
    memory = NounMatch(data.ROOT / "baselines/text601_k8_sum", ref)
    reader = capture.capture.reader()
    trace = load(split, paths["sketch"] + paths["photo"])
    reports = {}
    fields = {"source_id": src.cpu().numpy(), "class_id": ql.cpu().numpy(), "query_index": np.arange(len(src))}
    for name, a, b in views(trace, reader.visual, q, g, memory):
        table, per_row, pairs, size = evaluate(a, b, src, ql, gl)
        reports[name] = table
        if name in SAVE:
            fields[name+"_single"] = per_row.cpu().numpy()
            fields[name+"_pairs"] = pairs.float().cpu().numpy()
            fields["counts"] = size.int().cpu().numpy()
        print(name, *(round(v, 4) for v in (table["source_mean_gap"], table["single"]["category_top1"],
            table["within"]["one_way"], table["within"]["contrast_win"], table["within"]["same_choice"],
            table["within"]["shifted_one_way"])), round(time.monotonic()-start, 2), flush=True)
    path = data.OUT / f"geometry-{split}.npz"
    np.savez_compressed(path, **fields)
    data.encode.write_json(path.with_suffix(".json"), dict(split=split, queries=len(ql), photos=len(gl),
        coverage=coverage, sources=sources(), classes=cls, matched_photos=int(src.unique().numel()),
        source_matched=len(src), ordered_pairs=fields["counts"].sum(0).tolist(), bank=bank,
        results=reports, label_diagnostic=True, singles=SINGLES, paired_columns=model.COLUMNS,
        npz_sha256=data.encode.sha(path), branch="research/paired-domain-geometry", commit=commit,
        device=torch.cuda.get_device_name(), seconds=time.monotonic()-start))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
