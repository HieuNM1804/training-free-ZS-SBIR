"""Does the source-photo gap depend on the instance, or does the class explain it?"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.paired_domain_geometry import reference, study as original
from experiments.word_role_trajectory import study

data = study.data
SITES = ("input", "redraw", "other_drawing", "source", "other_photo", "other_source_photo")
PROMPTS = ("source", "target")


def sources():
    return {**study.sources(), **study.cross.common.sources(Path(__file__))}


def average(z, group):
    sizes = group.sum(1)
    return ((z * group[:, :, None]).sum(1) / sizes.clamp_min(1)[:, None]), sizes


def comparisons(v, nq, labels, photo, src, rows, node):
    q, g = v[:nq], v[nq:]
    positions = torch.arange(nq, device=q.device)
    columns = torch.arange(len(g), device=q.device)
    drawn = torch.zeros_like(columns, dtype=torch.bool)
    drawn[src] = True
    values, sizes = [], []
    for i in range(0, len(rows), 48):
        r, w = rows[i:i+48], node[i:i+48]
        same = labels[r, None] == labels[None]
        other = src[r, None] != src[None]
        photo_matches = (labels[r, None] == photo[None]) & (src[r, None] != columns[None])
        # All drawings retain their multiplicity. Each source photo has its own original row.
        choices = ((q, positions[None] == r[:, None]),
                   (q, (~other) & (positions[None] != r[:, None])),
                   (q, same & other),
                   (g, src[r, None] == columns[None]),
                   (g, photo_matches),
                   (g, photo_matches & drawn[None]))
        result, count = zip(*(average(z[:, :, w].permute(2, 0, 1), group) for z, group in choices))
        values.append(torch.stack(result, 1))
        sizes.append(torch.stack(count, 1))
    return torch.cat(values), torch.cat(sizes)


@torch.inference_mode()
def run(split, commit):
    data.setup()
    base = data.OUT / f"trajectory-{split}.npz"
    info = data.evaluate.read(base.with_suffix(".json"))
    assert info["npz_sha256"] == data.encode.sha(base) and info["sources"] == study.sources()
    q, g, ql, gl, paths, classes, coverage = data.evaluate.load_split(original.CACHE, split)
    assert classes == info["classes"] and coverage == info["coverage"]
    src = original.match(paths, ql, gl)
    reader = study.cross.common.capture.reader()
    x = original.load(split, paths["sketch"] + paths["photo"])["states"]
    words = data.word_banks()
    u = torch.cat([q["native"], g["native"]])
    arrays, peak = {}, 0.
    with np.load(base) as a:
        for prompt in PROMPTS:
            text = words[prompt]
            keys = np.unique(np.concatenate([a[tag+"_word"] for tag in ("plain","local")]))
            weights = 100 * (text[keys].double() - text.double().mean(0))
            parts = []
            for i in range(0, len(x), 256):
                step = reference.codes(x[i:i+256], reader.visual)
                peak = max(peak, float((step.sum(1) - u[i:i+256]).abs().max()))
                parts.append((step.double() @ weights.T).float())
            v = torch.cat(parts)
            del parts
            for tag in ("plain", "local"):
                rows = torch.as_tensor(a[tag+"_query_index"],device="cuda")
                node = torch.as_tensor(np.searchsorted(keys, a[tag+"_word"]),device="cuda")
                y, n = comparisons(v, len(ql), ql.cuda(), gl.cuda(), src, rows, node)
                assert (n[:, [0,3]] == 1).all() and (n[:, [2,4,5]] > 0).all()
                print(prompt, tag, n.amin(0).tolist(), peak, flush=True)
                arrays[tag+"_"+prompt] = y.cpu().numpy()
                arrays[tag+"_size"] = n.cpu().numpy()
            del v
    assert peak < 1e-4
    f = data.OUT / f"controls-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(split=split, sources=sources(),
        diagnostic=True, seed=42, device=torch.cuda.get_device_name(), branch=study.BRANCH,
        commit=commit, trace_error=peak, parts=info["parts"], sites=SITES, prompts=PROMPTS,
        original=info["npz_sha256"], npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
