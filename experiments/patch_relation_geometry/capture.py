"""Measure spatial structure once at the output of block 8 of the frozen visual encoder."""

import argparse
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from experiments.paired_domain_geometry import study
from tf_sbir import patch_relation_geometry as method
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches


data = study.data
CACHE = study.CACHE
DEST = data.ROOT / "structure"
BLOCK = 8


def sources():
    return {**study.sources(), **study.capture.common.sources(Path(__file__), Path(method.__file__))}


def tokens(reader, batch):
    v = reader.visual
    grid = v.conv1(batch).flatten(2).transpose(1, 2)
    cls = v.class_embedding.expand(len(grid), 1, -1)
    seq = v.ln_pre(torch.cat((cls, grid), dim=1) + v.positional_embedding).transpose(0, 1)
    for block in reader.blocks[:BLOCK]:
        seq = block(seq)
    return seq[1:].transpose(0, 1)


@torch.inference_mode()
def run(worker, commit):
    data.setup()
    start = time.monotonic()
    DEST.mkdir(exist_ok=True)
    reader = study.capture.capture.reader()
    relations = method.PatchRelations(device="cuda")
    mean = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    first = data.evaluate.read(CACHE/"seen/ready.json")["through_chunk"]
    end = data.evaluate.read(CACHE/"sketchy_2/ready.json")["through_chunk"]
    prior = Path("/kaggle/working/paired-domain-geometry/traces")
    code = sources()
    total = 0
    worst = 0.
    for n in range(first+worker, end, 2):
        rows = data.evaluate.read(CACHE / f"chunk-{n:04}.json")
        total += len(rows)
        signature = (data.encode.rows_digest(rows), code)
        dest = DEST / f"{n:04}.pt"
        if dest.exists():
            meta = torch.load(dest, weights_only=True, mmap=True)
            assert meta["signature"] == signature
            worst = max(worst, meta["error"])
            continue
        old = torch.load(prior / f"{n:04}.pt", weights_only=True, mmap=True)
        assert old["signature"][:2] == (signature[0], study.capture.signature())
        hist = {}
        dataset = data.encode.Pixels(CACHE / "pixels", rows)
        error = 0.
        pos = 0
        for raw in threaded_batches(dataset, 96, 2, True):
            pix = raw.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float()/255
            desc = relations.descriptors(tokens(reader, (pix-mean)/sd))
            sl = slice(pos, pos+len(pix))
            ref = old["fields"]["patches"][sl, BLOCK].cuda()
            error = max(error, float((desc["mean"]-F.normalize(ref-ref.mean(1, keepdim=True))).abs().max()))
            for name, t in desc.items():
                hist.setdefault(name, []).append(t.cpu())
            pos += len(pix)
        assert pos == len(rows) and error < 1e-4, error
        worst = max(worst, error)
        pack = {k: torch.cat(v) for k, v in hist.items()}
        assert all(torch.isfinite(v).all() and (v.norm(dim=1)-1).abs().max() < 1e-5 for v in pack.values())
        tmp = dest.with_suffix(".partial")
        torch.save(dict(fields=pack, signature=signature, error=error), tmp)
        tmp.replace(dest)
        if n % 16 < 2:
            print(n, total, worst, round(time.monotonic()-start, 1), flush=True)
    data.encode.write_json(data.OUT / f"capture-{worker}.json", dict(worker=worker, rows=total, commit=commit,
        block=BLOCK, site=relations.site.size(1), lag=relations.partial.size(1), max_error=worst,
        sources=code, branch="research/patch-relation-geometry", device=torch.cuda.get_device_name()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("worker", type=int)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.worker, args.commit)
