"""Cache one forward pass per original path for the last-block intervention study."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from experiments.lexical_rank_calibration import common as data
from tf_sbir import depiction_cross_moments as moment
from tf_sbir import patch_logit_evidence as evidence
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches
from tf_sbir.text_visual_fusion import CHECKPOINT_SHA, VisualReadouts


DEST = data.ROOT / "readouts"
CACHE = data.base.CACHE
COV_FIELDS = ("mean_uu", "mean_vv", "mean_cross", "mean_shuffled")


def signature():
    return tuple(data.encode.sha(path) for path in
                 (__file__, evidence.__file__, moment.__file__, data.encode.__file__)) + (CHECKPOINT_SHA,)


def reference():
    meta = data.evaluate.read(data.base.REF / "anchors.json")
    path = data.base.REF / "anchors.pt"
    assert meta["rows"] == meta["original"] == 4096 and not meta["rows_excluded"]
    assert data.encode.sha(path) == meta["bank_sha256"]
    return torch.load(path, weights_only=True, mmap=True), meta["bank_sha256"]


def reader():
    checkpoint = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    return VisualReadouts(checkpoint)


def forward(model, pixels, native, patch, words, axes):
    # decompose calls ln_2 first on the carrier, then on the actual CLS state.
    endpoints = []
    hook = model.blocks[-1].ln_2.register_forward_pre_hook(lambda layer, inputs: endpoints.append(inputs[0]))
    try:
        _, replay, delta, parts, error = evidence.decompose(model, pixels)
    finally:
        hook.remove()
    assert len(endpoints) == 2
    carrier, hidden = endpoints
    message = hidden - carrier
    discrepancy = max(float(error), float((native - replay).abs().max()),
                      float((patch - F.normalize(parts.sum(1))).abs().max()),
                      float((patch - F.normalize(message @ model.visual.proj)).abs().max()))
    assert discrepancy < 6e-5, discrepancy
    mass = delta.norm(dim=2)
    total = mass.sum(1, keepdim=True).clamp_min(1e-20)
    mass = mass / total
    # Same value_control_mix as patch_logit_evidence, without the unused controls.
    direction = F.normalize(parts, dim=2)
    centered = direction - (direction * mass[:, :, None]).sum(1, keepdim=True)
    local = replay[:, None, :] + total[:, :, None] * centered
    probability = (mass[:, :, None] * (100 * (local @ words.T)).softmax(2)).sum(1)
    normalized = parts / parts.sum(1).norm(dim=1)[:, None, None]
    moments = moment.describe(native, patch, normalized, F.normalize(delta, dim=2).half().float(),
                              mass, total[:, 0], *axes)
    results = {name: moments[name].half() for name in COV_FIELDS}
    results.update(c=carrier, m=message, mix=probability)
    return results, discrepancy


@torch.inference_mode()
def run(worker):
    data.setup()
    start = time.monotonic()
    DEST.mkdir(exist_ok=True)
    memory, digest = reference()
    axes = moment.axes(memory["native"], 16), moment.axes(memory["patch"], 16)
    model = reader()
    banks = data.word_banks()
    mean = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    count, worst = 0, 0.
    sig = signature()
    for n in range(worker, data.evaluate.read(CACHE / "staged.json")["chunks"], 2):
        paths = data.evaluate.read(CACHE / f"chunk-{n:04}.json")
        key = (data.encode.rows_digest(paths), sig, digest)
        dest = DEST / f"{n:04}.pt"
        count += len(paths)
        if dest.exists():
            pack = torch.load(dest, weights_only=True, mmap=True)
            assert pack["signature"] == key
            worst = max(worst, pack["error"])
            continue
        raw = torch.load(CACHE / f"features/{n:04}.pt", weights_only=True, mmap=True)
        assert raw["signature"][0] == key[0] and raw["signature"][2] == CHECKPOINT_SHA
        output = {}
        maximum = 0.
        for role, bank in (("sketch", "source"), ("photo", "target")):
            indices = [j for j, name in enumerate(paths) if name.split("/")[1] == role]
            if not indices:
                continue
            images = data.encode.Pixels(CACHE / "pixels", [paths[j] for j in indices])
            offset = 0
            for b in threaded_batches(images, 48, 2, True):
                pix = b.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float() / 255
                ids = indices[offset:offset + len(b)]
                native, patch = (raw["fields"][name][ids].cuda() for name in ("native", "patch"))
                fields, error = forward(model, (pix - mean) / sd, native, patch, banks[bank], axes)
                for name, values in fields.items():
                    if name not in output:
                        output[name] = torch.empty((len(paths), *values.shape[1:]), dtype=values.dtype)
                    output[name][ids] = values.cpu()
                maximum = max(maximum, error)
                offset += len(b)
            assert offset == len(indices)
        assert all(torch.isfinite(x).all() for x in output.values())
        assert (output["mix"].sum(1) - 1).abs().max() < 1e-5
        tmp = dest.with_suffix(".partial")
        torch.save({"signature": key, "fields": output, "error": maximum}, tmp)
        tmp.replace(dest)
        worst = max(worst, maximum)
        if n % 20 < 2:
            print(n, count, round(time.monotonic() - start, 1), worst, flush=True)
    data.encode.write_json(DEST / f"worker-{worker}.json", {
        "rows": count, "max_abs_error": worst, "seconds": time.monotonic() - start,
        "signature": sig, "bank": digest, "device": torch.cuda.get_device_name()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("worker", type=int, choices=[0, 1])
    run(parser.parse_args().worker)
