"""Trace the first CLS attention on the complete original Sketchy manifests."""

import argparse
from pathlib import Path

import torch
import time

from experiments.paired_domain_geometry import study
from tf_sbir import patch_input_domain as model
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches


data = study.data
CACHE = study.CACHE
DEST = data.ROOT / "input-trace"


def sources():
    return {**study.sources(), **study.capture.common.sources(Path(__file__), Path(model.__file__),
        data.ROOT/"tf_sbir/data.py", data.ROOT/"baselines/text601_k8_sum/native_clip.py")}


@torch.inference_mode()
def run(worker, commit):
    data.setup()
    reader = study.capture.capture.reader()
    dest = DEST
    dest.mkdir(exist_ok=True)
    first = data.evaluate.read(CACHE/"seen/ready.json")["through_chunk"]
    end = data.evaluate.read(CACHE/"sketchy_2/ready.json")["through_chunk"]
    mu = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    code = sources()
    total = 0
    worst = torch.zeros(5)
    start = time.monotonic()
    for n in range(first+worker, end, 2):
        paths = data.evaluate.read(CACHE/f"chunk-{n:04}.json")
        sig = (code, data.encode.rows_digest(paths))
        total += len(paths)
        out = dest/f"{n:04}.pt"
        if out.exists():
            old = torch.load(out, weights_only=True, mmap=True)
            assert old["signature"] == sig
            worst = torch.maximum(worst, old["errors"])
            continue
        ds = data.encode.Pixels(CACHE/"pixels", paths)
        a, b, err = [], [], []
        for img in threaded_batches(ds, 96, 2, True):
            x = img.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float()/255
            stats, sense, errors, _ = model.trace(reader.visual, (x-mu)/sd)
            a.append(stats.cpu())
            b.append(sense.cpu())
            err.append(errors.cpu())
        errors = torch.stack(err).max(0).values
        worst = torch.maximum(worst, errors)
        assert worst.max() < 2e-4, worst
        tmp = out.with_suffix(".partial")
        torch.save(dict(attn=torch.cat(a), sense=torch.cat(b), errors=errors, signature=sig), tmp)
        tmp.replace(out)
        if n%20 < 2:
            print(n, total, worst.tolist(), flush=True)
    data.encode.write_json(data.OUT / f"capture-{worker}.json", dict(worker=worker, rows=total, sources=code,
        errors=worst.tolist(), commit=commit, branch="research/patch-input-domain", device=torch.cuda.get_device_name(),
        columns=model.METRICS, sensory=model.SENSORY, seconds=time.monotonic()-start))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("worker", type=int, choices=[0, 1])
    p.add_argument("commit")
    args = p.parse_args()
    run(args.worker, args.commit)
