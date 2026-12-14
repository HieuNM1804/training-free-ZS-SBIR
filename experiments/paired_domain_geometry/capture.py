"""Trace the CLS residual stream and mean patch state on the two original Sketchy splits."""

import argparse
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from experiments.layernorm_fiber import capture, common
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches


data = common.data
CACHE = capture.CACHE
TRACE = data.ROOT / "traces"


def signature():
    return {**common.sources(Path(__file__)), "checkpoint": capture.CHECKPOINT_SHA}


def forward(reader, pixels, native, patch, words, axes):
    # Read only the states on the real trajectory. The reference path of the
    # final block separately enters ln_post immediately before the real output.
    cls, patches, output = [], [], []

    def pre(layer, inputs):
        cls.append(inputs[0][0])
        patches.append(inputs[0][1:].mean(0))

    def mid(layer, inputs):
        cls.append(inputs[0][0])

    hooks = [b.ln_1.register_forward_pre_hook(pre) for b in reader.blocks]
    hooks.extend(b.ln_2.register_forward_pre_hook(mid) for b in reader.blocks[:-1])
    hooks.append(reader.visual.ln_post.register_forward_pre_hook(lambda layer, inputs: output.append(inputs[0])))
    try:
        fields, error = capture.forward(reader, pixels, native, patch, words, axes)
    finally:
        for h in hooks:
            h.remove()
    assert len(output) == 2 and len(cls) == 23 and len(patches) == 12
    cls.extend((fields["c"] + fields["m"], output[1]))
    replay = F.normalize(reader.visual.ln_post(cls[-1]) @ reader.visual.proj)
    error = max(error, float((native - replay).abs().max()))
    assert error < 6e-5
    return fields, {"states": torch.stack(cls, 1), "patches": torch.stack(patches, 1)}, error


@torch.inference_mode()
def run(worker):
    data.setup()
    TRACE.mkdir(exist_ok=True)
    capture.DEST.mkdir(exist_ok=True)
    memory, bank = capture.reference()
    axes = capture.moment.axes(memory["native"], 16), capture.moment.axes(memory["patch"], 16)
    reader = capture.reader()
    words = data.word_banks()
    mu = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    lower = data.evaluate.read(CACHE / "seen/ready.json")["through_chunk"]
    upper = data.evaluate.read(CACHE / "sketchy_2/ready.json")["through_chunk"]
    start = time.monotonic()
    sources = signature()
    sig = capture.signature()
    processed = 0
    maximum = 0.
    for n in range(lower + worker, upper, 2):
        paths = data.evaluate.read(CACHE / f"chunk-{n:04}.json")
        digest = data.encode.rows_digest(paths)
        source = CACHE / f"features/{n:04}.pt"
        assert source.exists(), source
        raw = torch.load(source, weights_only=True, mmap=True)
        assert raw["signature"][0] == digest and raw["signature"][2] == capture.CHECKPOINT_SHA
        processed += len(paths)
        final = TRACE / f"{n:04}.pt"
        base = capture.DEST / f"{n:04}.pt"
        if final.exists() and base.exists():
            previous = torch.load(final, weights_only=True, mmap=True)
            assert previous["signature"] == (digest, sources, bank)
            assert torch.load(base, weights_only=True, mmap=True)["signature"] == (digest, sig, bank)
            maximum = max(maximum, previous["error"])
            continue
        buffers = [{}, {}]
        worst = 0.
        for kind, key in (("sketch", "source"), ("photo", "target")):
            ids = [i for i, p in enumerate(paths) if p.split("/")[1] == kind]
            if not ids:
                continue
            rows = data.encode.Pixels(CACHE / "pixels", [paths[i] for i in ids])
            pos = 0
            for batch in threaded_batches(rows, 48, 2, True):
                sl = ids[pos:pos+len(batch)]
                pos += len(batch)
                pixels = batch.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float() / 255
                u, v = [raw["fields"][k][sl].cuda() for k in ("native", "patch")]
                cached, extra, err = forward(reader, (pixels-mu)/sd, u, v, words[key], axes)
                for values, dest in zip((cached, extra), buffers, strict=True):
                    for k, t in values.items():
                        if k not in dest:
                            dest[k] = torch.empty((len(paths), *t.shape[1:]), dtype=t.dtype)
                        dest[k][sl] = t.cpu()
                worst = max(worst, err)
            assert pos == len(ids)
        maximum = max(maximum, worst)
        for fields, dest, code in zip(buffers, (base, final), (sig, sources), strict=True):
            assert all(torch.isfinite(v).all() for v in fields.values())
            temp = dest.with_suffix(".partial")
            torch.save(dict(fields=fields, signature=(digest, code, bank), error=worst), temp)
            temp.replace(dest)
        if n % 10 < 2:
            print(n, processed, maximum, round(time.monotonic()-start, 1), flush=True)
    assert not any(p.requires_grad for p in reader.visual.parameters())
    data.encode.write_json(data.OUT / f"trace-worker-{worker}.json", dict(worker=worker, rows=processed,
        bank=bank, sources=sources, max_error=maximum, device=torch.cuda.get_device_name(), chunks=[lower, upper],
        seconds=time.monotonic()-start, branch="research/paired-domain-geometry"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("worker", type=int, choices=[0, 1])
    run(p.parse_args().worker)
