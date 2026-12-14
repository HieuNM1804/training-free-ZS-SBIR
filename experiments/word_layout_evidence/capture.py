"""Independent word-wise measurements for the original Sketchy rows."""

import argparse
from pathlib import Path
import time

import torch

from experiments.relation_origin import capture as maps
from tf_sbir import word_layout_evidence as model
from tf_sbir import patch_logit_evidence as reader
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches

data, CACHE = maps.data, maps.CACHE
DEST = data.ROOT/"layout"
BRANCH = "research/word-layout-evidence"
AXES = ("layer00", "layer08", "share")


def sources():
    return {**maps.sources(), **maps.prior.study.capture.common.sources(
        Path(__file__), Path(model.__file__), Path(reader.__file__))}


@torch.inference_mode()
def run(worker, commit):
    data.setup()
    DEST.mkdir(exist_ok=True)
    start = time.monotonic()
    clip = maps.prior.study.capture.capture.reader()
    grid = maps.prior.method.PatchRelations(device="cuda")
    mean = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    banks = data.word_banks()
    first = data.evaluate.read(CACHE/"seen/ready.json")["through_chunk"]
    end = data.evaluate.read(CACHE/"sketchy_2/ready.json")["through_chunk"]
    code = sources()
    worst = torch.zeros(3)
    total = 0
    for n in range(first+worker, end, 2):
        rows = data.evaluate.read(CACHE/f"chunk-{n:04}.json")
        total += len(rows)
        signature = (data.encode.rows_digest(rows), code)
        dest = DEST/f"{n:04}.pt"
        if dest.exists():
            old = torch.load(dest, weights_only=True, mmap=True)
            assert old["signature"] == signature
            worst = torch.maximum(worst, old["errors"])
            continue
        ref = torch.load(maps.DEST/f"{n:04}.pt", weights_only=True, mmap=True)
        assert ref["signature"] == (signature[0],maps.sources())
        raw = torch.load(CACHE/f"features/{n:04}.pt", weights_only=True, mmap=True)
        assert raw["signature"][0] == signature[0]
        output = torch.full((len(rows),601,len(AXES)*2),torch.nan)
        errors = torch.zeros(3)
        for role, bank in (("sketch","source"),("photo","target")):
            indices = [j for j,p in enumerate(rows) if p.split("/")[1]==role]
            if not indices:
                continue
            pix = data.encode.Pixels(CACHE/"pixels", [rows[j] for j in indices])
            pos = 0
            for batch in threaded_batches(pix, 48, 2, True):
                ids = indices[pos:pos+len(batch)]
                pos += len(batch)
                x = batch.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255
                _, u, delta, parts, err = reader.decompose(clip,(x-mean)/sd)
                maps_batch = torch.stack([ref["fields"][k][ids] for k in AXES], 1).cuda()
                fields = model.read(parts,banks[bank])
                good = model.alignment(fields,maps_batch,grid)
                # Keep the original vocabulary and spatial codes. Break registration only.
                null = model.alignment(fields[:,:,grid.order],maps_batch,grid)
                replay = (u-raw["fields"]["native"][ids].cuda()).abs().max()
                check = model.alignment(fields[:1,:8].double(),maps_batch[:1].double(),grid)
                errors = torch.maximum(errors, torch.stack([err, replay,(check-good[:1,:8]).abs().max()]).float().cpu())
                output[ids] = torch.cat((good,null),2).cpu()
        assert torch.isfinite(output).all() and output.abs().max()<1+1e-5 and errors.max()<1e-4, errors
        worst = torch.maximum(worst, errors)
        tmp=dest.with_suffix(".partial")
        torch.save(dict(signature=signature, fields=output,errors=errors),tmp)
        tmp.replace(dest)
        if n%20<2:
            print(n, total, worst.tolist(), round(time.monotonic()-start,1), flush=True)
    data.encode.write_json(data.OUT/f"capture-{worker}.json",dict(worker=worker, rows=total, seed=42,
        sources=code, axes=AXES, max_error=worst.tolist(), branch=BRANCH, commit=commit,
        device=torch.cuda.get_device_name()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("worker",type=int,choices=(0,1))
    p.add_argument("commit")
    args=p.parse_args()
    run(args.worker,args.commit)
