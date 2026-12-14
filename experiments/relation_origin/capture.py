"""Locate the emergence of source-photo evidence without changing the frozen forward pass."""

import argparse
from pathlib import Path
import time

import torch

from experiments.patch_relation_geometry import capture as prior
from tf_sbir import patch_input_domain, relation_origin as model
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches

data = prior.data
CACHE = prior.CACHE
DEST = data.ROOT/"relations"
BRANCH = "research/relation-origin"


def sources():
    return {**prior.sources(), **prior.study.capture.common.sources(
        Path(__file__), Path(model.__file__), Path(patch_input_domain.__file__))}


@torch.inference_mode()
def run(worker, commit):
    data.setup()
    DEST.mkdir(exist_ok=True)
    start = time.monotonic()
    reader = prior.study.capture.capture.reader()
    grid = prior.method.PatchRelations(device="cuda")
    mean = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    first = data.evaluate.read(CACHE/"seen/ready.json")["through_chunk"]
    end = data.evaluate.read(CACHE/"sketchy_2/ready.json")["through_chunk"]
    code = sources()
    worst = torch.zeros(2)
    total = 0
    for n in range(first+worker, end, 2):
        rows = data.evaluate.read(CACHE / f"chunk-{n:04}.json")
        total += len(rows)
        signature = (data.encode.rows_digest(rows), code)
        dest = DEST/f"{n:04}.pt"
        if dest.exists():
            old = torch.load(dest, weights_only=True, mmap=True)
            assert old["signature"] == signature
            worst = torch.maximum(worst, old["errors"])
            continue
        ref = torch.load(prior.DEST/f"{n:04}.pt", weights_only=True, mmap=True)
        assert ref["signature"] == (signature[0], prior.sources())
        hist, pos = {}, 0
        dataset = data.encode.Pixels(CACHE/"pixels", rows)
        errors = torch.zeros(2)
        for raw in threaded_batches(dataset, 96, 2, True):
            x = raw.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float()/255
            out, fraction, err = model.trace(reader, (x-mean)/sd, grid)
            delta = (ref["fields"]["joint"][pos:pos+len(raw)].cuda()-out["layer08"]).abs().max()
            errors = torch.maximum(errors, torch.stack((delta, err.float().max())).cpu())
            for k, f in {**out, "pc_share": fraction.float()[:, None]}.items():
                hist.setdefault(k, []).append(f.cpu())
            pos += len(raw)
        worst = torch.maximum(worst, errors)
        assert pos == len(rows) and worst[0] < 1e-4 and worst[1] < 1e-9, worst
        pack = {k: torch.cat(v) for k, v in hist.items()}
        assert all(torch.isfinite(v).all() for v in pack.values())
        tmp = dest.with_suffix(".partial")
        torch.save(dict(fields=pack, signature=signature, errors=errors), tmp)
        tmp.replace(dest)
        if n % 20 < 2:
            print(n, total, worst.tolist(), round(time.monotonic()-start, 1), flush=True)
    data.encode.write_json(data.OUT/f"capture-{worker}.json", dict(worker=worker, rows=total, commit=commit,
        seed=42, max_error=worst.tolist(), sources=code, branch=BRANCH, device=torch.cuda.get_device_name()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("worker", type=int, choices=(0,1))
    p.add_argument("commit")
    args = p.parse_args()
    run(args.worker, args.commit)
