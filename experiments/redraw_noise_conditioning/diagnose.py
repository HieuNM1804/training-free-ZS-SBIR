"""Predict cross-channel movement in other real drawings, excluding the sketch used for prediction."""

import argparse
from collections import defaultdict
from pathlib import Path
import re
import time

import numpy as np
import torch

from experiments.query_cue_dependence import study as base
from experiments.redraw_noise_conditioning import study
from experiments.text_visual_fusion import encode, evaluate
from tf_sbir import redraw_noise as method
from tf_sbir.single_noun import geometry


def other_drawings(paths):
    ids = [(Path(p).parent.name, re.sub(r"-[0-9]+$", "", Path(p).stem)) for p in paths]
    by = defaultdict(list)
    for i, source in enumerate(ids):
        by[source].append(i)
    width = max(map(len, by.values())) - 1
    indices = torch.zeros((len(paths), width), dtype=torch.long)
    valid = torch.zeros_like(indices, dtype=torch.bool)
    for i, source in enumerate(ids):
        peers = [k for k in by[source] if k != i]
        indices[i, :len(peers)] = torch.tensor(peers)
        valid[i, :len(peers)] = True
    return indices.cuda(), valid.cuda()


@torch.inference_mode()
def run(split):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    q, _, ql, gl, paths, classes, coverage = evaluate.load_split(base.CACHE, split)
    bank = evaluate.read(base.REF / "anchors.json")
    assert bank["rows"] == bank["original"] == 4096 and bank["rows_excluded"] == 0
    assert encode.sha(base.REF / "anchors.pt") == bank["bank_sha256"]
    mem = torch.load(base.REF / "anchors.pt", mmap=True, weights_only=True)
    mu, wu, _ = geometry(mem["native"])
    mv, wv, _ = geometry(mem["patch"])
    yu, yv = (q["native"] - mu) @ wu, (q["patch"] - mv) @ wv
    indices, valid = other_drawings(paths["sketch"])
    eligible = valid.sum(1) >= 2
    arrays = {}
    for dst, parts, local in study.chunks(paths["sketch"], split):
        ix, mask = indices[dst], valid[dst]
        count = mask.sum(1).clamp_min(1)
        def deviations(x):
            values = x[ix]
            average = (mask[:, :, None] * values).sum(1) / count[:, None]
            return ((values - average[:, None, :]) * mask[:, :, None]).transpose(1, 2)
        du, dv = deviations(yu), deviations(yv)
        for scale in ("location", "mean"):
            hu, hv = method.patch_factors(parts, local["directions"], local["mass"], local["variation"], wu, wv, scale)
            for mode, v in (("same", hv), ("shuffled", hv.roll(17, 1))):
                prof = method.cross_sign_gain(du, dv, hu, v)
                pooled = prof.sum(1) / count
                name = scale + "/" + mode
                if name not in arrays:
                    arrays[name] = torch.empty(len(ql))
                arrays[name][dst] = pooled.cpu()
    keep = eligible.cpu().numpy()
    results = {k: a.numpy() for k, a in arrays.items()}
    scores = {}
    for name, value in results.items():
        value[~keep] = np.nan
        scores[name] = {"mean_log_bayes_factor": float(np.nanmean(value, dtype=np.float64)),
                        "median": float(np.nanmedian(value)), "positive_fraction": float((value[keep] > 0).mean())}
    ci = {}
    for scale in ("location", "mean"):
        a = results[scale + "/same"][keep]
        b = results[scale + "/shuffled"][keep]
        ci[scale + "/same_minus_shuffled"] = [v / 100 for v in base.ci(a, b, ql.numpy()[keep])]
        ci[scale + "/same_minus_zero"] = [v / 100 for v in base.ci(a, np.zeros_like(a), ql.numpy()[keep])]
    f = study.OUT / f"other-drawings-{split}.npz"
    np.savez_compressed(f, **results, eligible=keep, peer_count=valid.sum(1).cpu().numpy(), class_id=ql.numpy(),
                        query_index=np.arange(len(ql)))
    encode.write_json(f.with_suffix(".json"), {"split": split, "diagnostic_only": True, "sources": study.sources(Path(__file__)),
                      "scores_diagnostic": scores, "paired_95ci": ci, "eligible": int(keep.sum()), "queries": len(ql),
                      "photos": len(gl), "coverage": coverage, "bank": bank["bank_sha256"], "seed": 42,
                      "hardware": torch.cuda.get_device_name(), "npz_sha256": encode.sha(f), "seconds": time.monotonic() - start})
    print(split, int(keep.sum()), scores, ci, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=study.SPLITS, required=True)
    run(parser.parse_args().split)
