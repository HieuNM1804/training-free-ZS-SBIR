"""Measure how much predictable and unpredictable information transfers across drawings."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.held_head_prediction import study
from experiments.query_cue_dependence import crossover

data = study.data


def features(x, memory):
    values = []
    for part in x.split(96):
        values.append(memory.predict(part, controls=False)["held"])
    pred = torch.cat(values)
    observed = x - memory.mean
    out = {}
    for key, v in (("all", observed), ("pred", pred), ("residual", observed - pred)):
        out[key] = F.normalize(v, dim=2)
    return out, observed.square().sum(2), (observed - pred).square().sum(2)


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, paths, classes, coverage, idx, meta, err = data.base.prepare(split, "full", 601, 10)
    memory = study.reference(meta)
    through = data.evaluate.read(study.CACHE / split / "ready.json")["through_chunk"]
    left, qvar, qerr = features(study.load_heads(paths["sketch"], through), memory)
    right, gvar, gerr = features(study.load_heads(paths["photo"], through), memory)
    # Labels and instance IDs are only consulted after the representation is complete.
    _, ids, mask = data.source_photos(paths, g["p"])
    perm, _ = crossover.make_assignments(paths["sketch"], ql.numpy(), 0)
    valid = perm["instance"] != idx
    source = torch.from_numpy(ids[:, 0]).cuda()
    arrays = {"query_index": idx, "eligible": valid, "source_row": ids[:, 0], "class_id": ql.numpy()}
    for tag, order in perm.items():
        arrays["permutation/" + tag] = order
    stats = {}
    intervals = {}
    for domain, bank in (("sketch", left), ("photo", right)):
        for mode in ("all", "pred", "residual"):
            def score(index):
                target = bank[mode][source[index]] if domain == "photo" else bank[mode][index]
                return (left[mode] * target).sum(2).cpu().numpy()
            same = score(idx if domain == "photo" else perm["instance"])
            other = score(perm["class"])
            wrong = score(perm["other_class"])
            for contrast, v in (("instance", same - other), ("category", other - wrong)):
                key = "/".join((domain, mode, contrast))
                arrays[key] = v
                stats[key] = float(v[valid].mean(dtype=np.float64))
        for contrast in ("instance", "category"):
            for k, control in (("residual", "pred"), ("residual", "all"), ("residual", "zero")):
                name = "/".join((domain, k, contrast))
                a = arrays[name][valid].mean(1, dtype=np.float64)
                b = np.zeros_like(a) if control == "zero" else arrays[name.replace(k, control)][valid].mean(1, dtype=np.float64)
                intervals[name + "-vs-" + control] = [x / 100 for x in data.base.ci(a, b, ql.numpy()[valid])]
    r2 = {role: float(1 - errors.double().sum() / variance.double().sum())
          for role, errors, variance in (("sketch", qerr, qvar), ("photo", gerr, gvar))}
    file = data.OUT / f"forecast-{split}.npz"
    np.savez_compressed(file, **arrays)
    src = study.common.sources(Path(__file__), Path(study.__file__), Path(study.capture.__file__),
                               Path(study.prediction.__file__), Path(crossover.__file__), Path(study.capture.heads.__file__))
    data.encode.write_json(file.with_suffix(".json"), dict(split=split, seed=42, sources=src, queries=len(idx),
             classes=classes, photos=len(gl), coverage=coverage, multiple_sources=int((mask.sum(1) > 1).sum()),
             bank=meta["bank_sha256"], npz_sha256=data.encode.sha(file), device=torch.cuda.get_device_name(),
             eligible=int(valid.sum()), contrast=stats, class_bootstrap=intervals, r2=r2, diagnostic_only=True))
    print(split, stats, r2, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=data.SPLITS)
    run(parser.parse_args().split)
