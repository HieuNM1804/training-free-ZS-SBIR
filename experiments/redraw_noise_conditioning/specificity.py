"""Change which sketch supplies the covariance and hold the validation redraws fixed."""

import argparse
from collections import defaultdict
from pathlib import Path
import re
import time

import numpy as np
import torch

from experiments.query_cue_dependence import crossover, study as base
from experiments.redraw_noise_conditioning import study
from experiments.text_visual_fusion import encode, evaluate
from tf_sbir import redraw_noise as method
from tf_sbir.single_noun import geometry


def held_out(paths, sibling):
    keys = [(Path(p).parent.name, re.sub(r"-[0-9]+$", "", Path(p).stem)) for p in paths]
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        groups[key].append(i)
    rows = [[j for j in groups[k] if j not in (i, sibling[i])] for i, k in enumerate(keys)]
    width = max(map(len, rows))
    ids = np.zeros((len(rows), width), dtype=np.int64)
    mask = np.zeros((len(rows), width), dtype=bool)
    for i, row in enumerate(rows):
        ids[i, :len(row)] = row
        mask[i, :len(row)] = True
    return torch.from_numpy(ids).cuda(), torch.from_numpy(mask).cuda()


def log_evidence(factor, projected, mask):
    solved = method.solve(factor, projected)
    energy = ((projected * solved).sum(1) * mask).sum(1) / mask.sum(1).clamp_min(1)
    logdet = 2 * factor.diagonal(dim1=1, dim2=2).log().sum(1).to(energy)
    return (energy - logdet) / 2


@torch.inference_mode()
def run(split):
    started = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    q, _, ql, gl, paths, classes, coverage = evaluate.load_split(base.CACHE, split)
    meta = evaluate.read(base.REF / "anchors.json")
    assert meta["rows"] == meta["original"] == 4096 and meta["rows_excluded"] == 0
    assert encode.sha(base.REF / "anchors.pt") == meta["bank_sha256"]
    mem = torch.load(base.REF / "anchors.pt", mmap=True, weights_only=True)
    mu, wu, _ = geometry(mem["native"])
    mv, wv, _ = geometry(mem["patch"])
    yu, yv = (q["native"] - mu) @ wu, (q["patch"] - mv) @ wv
    permutations, _ = crossover.make_assignments(paths["sketch"], ql.numpy(), 0)
    perm = {"self": np.arange(len(ql)), **permutations}
    target_for_donor = {k: np.argsort(v) for k, v in perm.items()}
    peers, use = held_out(paths["sketch"], perm["instance"])
    eligible = (use.sum(1) >= 2).cpu().numpy()
    results = {}
    for dst, parts, local in study.chunks(paths["sketch"], split):
        hu, hv = method.patch_factors(parts, local["directions"], local["mass"], local["variation"], wu, wv, "mean")
        common = method.system(hu, hv)
        su, sv = method.system(hu), method.system(hv)
        for name, target in target_for_donor.items():
            ix = target[dst]
            which = peers[ix]
            mask = use[ix]
            count = mask.sum(1).clamp_min(1)
            def deviations(features):
                values = features[which]
                center = (values * mask[:, :, None]).sum(1) / count[:, None]
                return ((values - center[:, None, :]) * mask[:, :, None]).transpose(1, 2)
            a, b = hu @ deviations(yu), hv @ deviations(yv)
            modes = {"shared": log_evidence(common, a + b, mask), "flipped": log_evidence(common, a - b, mask),
                     "separate": log_evidence(su, a, mask) + log_evidence(sv, b, mask)}
            for mode, v in modes.items():
                key = name + "/" + mode
                if key not in results:
                    results[key] = torch.empty(len(ql))
                results[key][ix] = v.cpu()
    arr = {n: v.numpy() for n, v in results.items()}
    for v in arr.values():
        v[~eligible] = np.nan
    classes_per_row = ql.numpy()[eligible]
    def interval(a, b):
        return [v / 100 for v in base.ci(a[eligible], b[eligible], classes_per_row)]
    cor = "self/shared"
    ci = {other: interval(arr[cor], arr[other]) for other in ("self/flipped", "self/separate", "instance/shared",
                                                             "class/shared", "other_class/shared")}
    cov_ci = {}
    own = arr[cor] - arr["self/separate"]
    for donor in ("instance", "class", "other_class"):
        cov_ci[donor] = interval(own, arr[donor + "/shared"] - arr[donor + "/separate"])
    scores = {n: float(np.nanmean(v, dtype=np.float64)) for n, v in arr.items()}
    f = study.OUT / f"specificity-{split}.npz"
    np.savez_compressed(f, **arr, eligible=eligible, peer_count=use.sum(1).cpu().numpy(), query_index=np.arange(len(ql)),
                        class_id=ql.numpy(), **{"donor/" + k: v for k, v in perm.items()})
    encode.write_json(f.with_suffix(".json"), {"split": split, "diagnostic_only": True, "scores_diagnostic": scores,
                      "sources": study.sources(Path(__file__), Path(crossover.__file__)), "eligible": int(eligible.sum()),
                      "paired_95ci": ci, "difference_of_cross_terms_95ci": cov_ci,
                      "queries": len(ql), "photos": len(gl), "coverage": coverage, "bank": meta["bank_sha256"],
                      "seed": 42, "hardware": torch.cuda.get_device_name(), "npz_sha256": encode.sha(f),
                      "seconds": time.monotonic() - started})
    print(split, int(eligible.sum()), scores, ci, cov_ci, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=study.SPLITS, required=True)
    run(p.parse_args().split)
