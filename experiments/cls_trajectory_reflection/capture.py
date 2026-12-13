"""Read CLS at the entry of the final block, without editing pixels or activations."""

import argparse
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from experiments.layernorm_fiber import common
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches


data = common.data
CACHE = common.capture.CACHE
DEST = data.ROOT / "trajectory"


def signature():
    return (data.encode.sha(__file__), data.encode.sha(data.encode.__file__), common.capture.CHECKPOINT_SHA)


@torch.inference_mode()
def run(worker, split):
    data.setup()
    start = time.monotonic()
    model = common.capture.reader()
    mean = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    DEST.mkdir(exist_ok=True)
    count, worst = 0, 0.
    sketchy = data.evaluate.read(CACHE / "sketchy_2/ready.json")["through_chunk"]
    through = sketchy if split == "sketchy" else data.evaluate.read(CACHE / "tuberlin/ready.json")["through_chunk"]
    first = data.evaluate.read(CACHE / "seen/ready.json")["through_chunk"] if split == "sketchy" else sketchy
    for n in range(first + worker, through, 2):
        rows = data.evaluate.read(CACHE / f"chunk-{n:04}.json")
        dest = DEST / f"{n:04}.pt"
        sig = signature(), data.encode.rows_digest(rows)
        count += len(rows)
        if dest.exists():
            pack = torch.load(dest, weights_only=True, mmap=True)
            assert pack["signature"] == sig
            worst = max(worst, pack["error"])
            continue
        images = data.encode.Pixels(CACHE / "pixels", rows)
        tensors, outputs = [], []
        for b in threaded_batches(images, 96, 2, True):
            pix = b.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float() / 255
            v = model.visual
            x = v.conv1((pix - mean) / sd).flatten(2).transpose(1, 2)
            tokens = torch.cat((v.class_embedding.expand(len(x), 1, -1), x), 1)
            h = v.ln_pre(tokens + v.positional_embedding).transpose(0, 1)
            states = []
            for j, block in enumerate(model.blocks[:-1], 1):
                h = block(h)
                if j in (3, 6, 9, 10, 11):
                    states.append(h[0])
            tensors.append(torch.stack(states, dim=1).cpu())
            outputs.append(F.normalize(v.ln_post(model.blocks[-1](h)[0]) @ v.proj).cpu())
        old = torch.load(CACHE / f"features/{n:04}.pt", weights_only=True, mmap=True)
        assert old["signature"][0] == sig[1]
        error = float((torch.cat(outputs) - old["fields"]["native"]).abs().max())
        assert error < 1e-5, error
        worst = max(worst, error)
        tmp = dest.with_suffix(".partial")
        torch.save(dict(hidden=torch.cat(tensors), signature=sig, error=error), tmp)
        tmp.replace(dest)
        if (n - first) % 24 < 2:
            print(n, count, worst, flush=True)
    data.encode.write_json(DEST / f"{split}-{worker}.json", dict(rows=count, error=worst, signature=signature(),
                           device=torch.cuda.get_device_name(), seconds=time.monotonic() - start))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("worker", type=int, choices=(0, 1))
    p.add_argument("split", choices=("sketchy", "tuberlin"))
    args = p.parse_args()
    run(args.worker, args.split)
