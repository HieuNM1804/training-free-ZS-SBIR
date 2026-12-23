"""Use an untouched gallery for retrieval and score predictions of another drawing separately."""

from collections import defaultdict
from pathlib import Path
import re

import numpy as np
import torch

from experiments.patch_evidence_cancellation import capture
from experiments.query_cue_dependence import study as base
from experiments.text_visual_fusion import encode, evaluate


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results"
PATCHES = Path("/kaggle/working/patch-evidence-cancellation/local-evidence")
SPLITS = ("sketchy_1", "sketchy_2", "tuberlin")


def sources(*extra):
    files = (Path(__file__), Path(capture.__file__), Path(capture.method.__file__),
             Path(encode.__file__), *extra)
    return {**base.sources(), **{p.relative_to(ROOT).as_posix(): encode.sha(p) for p in files}}


def setup():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUT.mkdir(exist_ok=True)


def sketch_patches(paths, through, fields, batch=32):
    positions = defaultdict(list)
    for i, path in enumerate(paths):
        positions[path].append(i)
    seen = set()
    signature = capture.signature()
    for part in range(through):
        names = evaluate.read(base.CACHE / f"chunk-{part:04}.json")
        pairs = [(i, j) for i, p in enumerate(names) for j in positions.get(p, ())]
        if not pairs:
            continue
        cache = torch.load(PATCHES / f"{part:04}.pt", mmap=True, weights_only=True)
        assert tuple(cache["signature"]) == (encode.rows_digest(names), signature)
        for offset in range(0, len(pairs), batch):
            src, dst = map(list, zip(*pairs[offset:offset + batch]))
            assert seen.isdisjoint(dst)
            seen.update(dst)
            values = {name: cache["fields"][name][src].cuda().float() for name in fields}
            yield dst, values
    assert len(seen) == len(paths)


def peer_target(paths, reference):
    """Build the evaluation target only after every individual prediction has been formed."""
    keys = [(Path(p).parent.name, re.sub(r"-[0-9]+$", "", Path(p).stem)) for p in paths]
    keys_to_index = {key: i for i, key in enumerate(sorted(set(keys)))}
    ids = torch.tensor([keys_to_index[k] for k in keys], device=reference.device)
    totals = reference.new_zeros((len(keys_to_index), reference.shape[1]), dtype=torch.float64)
    totals.index_add_(0, ids, reference.double())
    counts = torch.bincount(ids)[ids] - 1
    valid = counts > 0
    target = (totals[ids] - reference.double()) / counts.clamp_min(1)[:, None]
    assert torch.allclose(target[valid].sum(1), torch.ones_like(counts[valid], dtype=torch.float64), atol=1e-6)
    return target.float(), valid


def predictive_scores(paths, target_p, predictions):
    target, valid = peer_target(paths, target_p)
    diag = {}
    for name, p in predictions.items():
        assert p.shape == target.shape and p.isfinite().all() and p.min() >= 0
        assert (p.sum(1) - 1).abs().max() < 1e-5
        logp = p.clamp_min(1e-30).log()
        values = torch.stack((-(target * logp).sum(1), (p - target).square().sum(1),
                              -(p * logp).sum(1)), 1)
        values[~valid] = float("nan")
        diag[name] = values.cpu().numpy()
    return diag, valid.cpu().numpy()


def metric(score, qlabels, glabels, split, canonical=False):
    score = score.cpu()
    mk, pk = (200, 200) if split == "sketchy_2" else (0, 100)
    values = evaluate.batched_metrics(score, qlabels, glabels, mk, pk)
    if canonical:
        direct = evaluate.evaluate_batch(list(zip(score, qlabels, strict=True)), glabels, mk, pk)
        assert (values - direct).abs().max() < 1e-6
    return values


def write(name, split, results, diagnostics, valid, qlabels, glabels, idx, classes, coverage,
          hashes, bank, extra):
    arrays = {tag: torch.cat(parts).numpy() for tag, parts in results.items()}
    per = OUT / f"{name}-{split}.npz"
    np.savez_compressed(per, **arrays, **{"peer/" + k: v for k, v in diagnostics.items()},
                        peer_valid=valid, class_id=qlabels.numpy(), query_index=idx)
    scores = {tag: (100 * a.mean(0, dtype=np.float64)).tolist() for tag, a in arrays.items()}
    predict = {tag: a[valid].mean(0, dtype=np.float64).tolist() for tag, a in diagnostics.items()}
    record = {"split": split, "scores": scores, "peer_scores": predict,
              "peer_columns": ["cross_entropy_nats", "squared_distance_to_mean", "entropy_nats"],
              "peer_eligible": int(valid.sum()), "queries": len(qlabels), "photos": len(glabels),
              "classes": classes, "coverage": coverage, "sources": hashes, "anchors": 4096,
              "bank": bank, "seed": 42, "hardware": torch.cuda.get_device_name(),
              "npz_sha256": encode.sha(per), **extra}
    encode.write_json(per.with_suffix(".json"), record)
    print(split, sorted([(round(v[0], 4), k) for k, v in scores.items()], reverse=True)[:7],
          "predictive", predict, flush=True)
