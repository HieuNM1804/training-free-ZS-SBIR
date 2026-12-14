"""One frozen forward pass per original Sketchy input. Replay AP and P with the canonical evaluator."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.layernorm_fiber import independent
from experiments.patch_relation_geometry import cross, study
from tf_sbir import patch_relation_retrieval as api
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches


data = study.data


def sources():
    return {**cross.sources(), **study.original.capture.common.sources(
        Path(__file__), Path(api.__file__), Path(independent.__file__),
        data.ROOT/"tf_sbir/data.py", data.ROOT/"tf_sbir/reflected_retrieval.py",
        data.ROOT/"tf_sbir/local_agreement_retrieval.py", data.ROOT/"baselines/text601_k8_sum/native_clip.py")}


@torch.inference_mode()
def run(split, commit):
    data.setup()
    cache = study.CACHE
    file = data.OUT/f"cross-{split}.json"
    info = data.evaluate.read(file)
    assert info["sources"] == cross.sources() and data.encode.sha(file.with_suffix(".npz")) == info["npz_sha256"]
    paths = data.evaluate.read(cache/split/"rows.json")
    checkpoint = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    encoder = api.PatchRelationRetrieval(checkpoint, data.base.REF/"anchors.pt")
    mu = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    labels, batches, errors, lists = {}, {}, {}, {}
    for role in ("sketch", "photo"):
        rows = sorted(p for p in paths if p.split("/")[1] == role)
        lists[role] = rows
        original = ["/kaggle/working/clip-rank/"+p.split("/", 1)[0]+"/input/"+p.split("/", 1)[1] for p in rows]
        assert info["coverage"][role] == dict(count=len(rows), path_sha256=data.encode.rows_digest(original))
        labels[role] = torch.tensor([info["classes"].index(p.split("/")[2]) for p in rows])
        hist = defaultdict(list)
        for i, b in enumerate(threaded_batches(data.encode.Pixels(cache/"pixels", rows), 48, 2, True)):
            x = b.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float()/255
            out = encoder.encode((x-mu)/sd, role)
            if i == 0:
                errors[role] = independent.verify_batch(encoder, rows[:len(b)], role, out)
            for k, val in out.items():
                hist[k].append(val)
            if i % 128 == 0:
                print(role, i, errors, flush=True)
        batches[role] = {k: torch.cat(vals) for k, vals in hist.items()}
        assert all(len(vals) == len(rows) and torch.isfinite(vals).all() for vals in batches[role].values())
    assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
    ql, gl = labels["sketch"], labels["photo"]
    src = study.original.match(lists, ql, gl)
    mk, pk = (200, 200) if split == "sketchy_2" else (0, 100)
    vals, ranks = [], []
    for i in range(0, len(ql), 64):
        sl = slice(i, i+64)
        scores = encoder.scores({k: v[sl] for k, v in batches["sketch"].items()}, batches["photo"])
        vals.append(data.evaluate.evaluate_batch(list(zip(scores.cpu(), ql[sl], strict=True)), gl, mk, pk))
        rank = study.original.singles(scores, src[sl], ql[sl].cuda(), gl.cuda(), torch.zeros(len(gl), device="cuda"))
        ranks.append(rank[:, 6].cpu())
    result, within = torch.cat(vals).numpy(), torch.cat(ranks).numpy()
    with np.load(file.with_suffix(".npz")) as old:
        np.testing.assert_array_equal(old["class_id"], ql.numpy())
        np.testing.assert_array_equal(old["source_id"], src.cpu().numpy())
        diff = result.astype(float)-old["local_joint"]
        flips = int(np.count_nonzero((within < 11) != (old["local_joint_single"][:, 3] < 11)))
    assert np.max(np.abs(diff.mean(0))) < 1e-5
    output = data.OUT/f"pixels-{split}.npz"
    np.savez_compressed(output, scores=result, within=within, class_id=ql.numpy(), source_id=src.cpu().numpy())
    report = dict(split=split, classes=info["classes"], coverage=info["coverage"], sources=sources(),
        bank=info["bank"], queries=len(ql), photos=len(gl), device=torch.cuda.get_device_name(),
        branch="research/patch-relation-geometry", commit=commit, npz_sha256=data.encode.sha(output),
        reference=data.encode.sha(file), errors=errors, metrics=(100*result.mean(0, dtype=float)).tolist(),
        change=(100*diff.mean(0)).tolist(), maximum=np.abs(diff).max(0).tolist(), within_flips=flips)
    data.encode.write_json(output.with_suffix(".json"), report)
    print(report["metrics"], report["change"], flips, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
