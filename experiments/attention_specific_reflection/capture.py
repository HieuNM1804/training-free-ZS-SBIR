"""Record the per-image attention contrasts for a fixed split of the original inputs."""

import argparse
from pathlib import Path
import time

import torch

from experiments.layernorm_fiber import common
from experiments.lexical_rank_calibration import head_interchange as heads
from tf_sbir import attention_specific_reflection as method
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches

data = common.data
CACHE = common.capture.CACHE
DEST = data.ROOT / "contrasts"


def signature():
    return data.encode.sha(__file__) + data.encode.sha(heads.__file__) + data.encode.sha(method.__file__) + common.capture.CHECKPOINT_SHA


@torch.inference_mode()
def run(worker, phase):
    data.setup()
    start = time.monotonic()
    model = common.capture.reader()
    out = model.blocks[-1].attn.out_proj.weight
    mean = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    DEST.mkdir(exist_ok=True)
    count = 0
    worst = 0.
    last = "sketchy_2" if phase == "sketchy" else "tuberlin"
    through = data.evaluate.read(CACHE / last / "ready.json")["through_chunk"]
    seen = data.evaluate.read(CACHE / "seen/ready.json")["through_chunk"]
    first = seen if phase == "sketchy" else data.evaluate.read(CACHE / "sketchy_2/ready.json")["through_chunk"]
    for n in range(first + worker, through, 2):
        rows = data.evaluate.read(CACHE / f"chunk-{n:04}.json")
        ids = list(range(len(rows)))
        if not ids:
            continue
        paths = [rows[i] for i in ids]
        dest = DEST / f"{n:04}.pt"
        sig = (signature(), data.encode.rows_digest(paths))
        count += len(ids)
        if dest.exists():
            pack = torch.load(dest, weights_only=True, mmap=True)
            assert pack["signature"] == sig
            worst = max(worst, pack["error"])
            continue
        images = data.encode.Pixels(CACHE / "pixels", paths)
        values = []
        for b in threaded_batches(images, 96, 2, True):
            pix = b.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float() / 255
            _, weights, value = heads.read_heads(model, (pix - mean) / sd)
            values.append(method.nested(weights, value, out))
        fields = {k: torch.cat([b[k] for b in values]) for k in values[0]}
        x = fields.pop("full")
        old = torch.load(common.capture.DEST / f"{n:04}.pt", weights_only=True, mmap=True)
        assert old["signature"][0] == data.encode.rows_digest(rows)
        error = float((x - old["fields"]["m"][ids].cuda()).abs().max())
        assert error < 1e-4, error
        worst = max(worst, error)
        tmp = dest.with_suffix(".partial")
        torch.save(dict(fields={k: v.cpu() for k, v in fields.items()}, ids=ids, signature=sig, error=error), tmp)
        tmp.replace(dest)
        if n % 20 < 2:
            print(n, count, worst, flush=True)
    data.encode.write_json(DEST / f"{phase}-{worker}.json", dict(rows=count, error=worst, signature=signature(),
                           device=torch.cuda.get_device_name(), seconds=time.monotonic() - start))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("worker", type=int, choices=[0, 1])
    p.add_argument("--phase", choices=("sketchy", "tuberlin"), default="sketchy")
    args = p.parse_args()
    run(args.worker, args.phase)
