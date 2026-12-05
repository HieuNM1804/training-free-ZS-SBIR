"""Encode disjoint chunks on one selected GPU. Resume from verified chunks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

import tf_sbir.cls_patch_selectivity as method
from tf_sbir.data import CLIP_MEAN, CLIP_STD
from stage import digest, write_json


CHECKPOINT_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"


def load_pixels(path):
    with Image.open(path) as source:
        rgb = source.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        return torch.from_numpy(np.array(rgb))


def parameter_hash(visual):
    checksum = hashlib.sha256()
    for name, param in visual.named_parameters():
        checksum.update(name.encode())
        checksum.update(param.detach().cpu().contiguous().numpy().tobytes())
    return checksum.hexdigest()


@torch.inference_mode()
def run(args):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with args.checkpoint.open("rb") as handle:
        checkpoint_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    if checkpoint_hash != CHECKPOINT_SHA256:
        raise ValueError(f"Unexpected checkpoint {checkpoint_hash}")
    visual = torch.jit.load(str(args.checkpoint), map_location="cpu").visual.eval().cuda()
    readout = method.FinalPatchReadout(visual)
    before = parameter_hash(visual)
    code_hash = digest(Path(method.__file__).read_bytes() + Path(__file__).read_bytes())
    mean = torch.tensor(CLIP_MEAN, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device="cuda").view(1, 3, 1, 1)
    out = args.out
    cache = out / "features"
    cache.mkdir(exist_ok=True)
    checks = []
    processed = 0
    start = time.monotonic()
    chunk_id = args.worker
    with ThreadPoolExecutor(max_workers=args.readers) as readers, ThreadPoolExecutor(max_workers=1) as prefetch:
        def read_batch(paths):
            images = list(readers.map(load_pixels, (out / "pixels" / p for p in paths)))
            return torch.stack(images).pin_memory()

        while True:
            ready = out / f"chunk-{chunk_id:04}.json"
            if not ready.exists():
                end = out / "staged.json"
                if end.exists() and chunk_id >= json.loads(end.read_text())["chunks"]:
                    break
                time.sleep(1)
                continue
            rows = json.loads(ready.read_text())
            dest = cache / f"{chunk_id:04}.pt"
            signature = (code_hash, checkpoint_hash, digest("\n".join(rows).encode()))
            if dest.exists():
                if tuple(torch.load(dest, weights_only=True)["signature"]) != signature:
                    raise ValueError(f"Cache signature mismatch for {dest}")
                chunk_id += args.workers
                continue
            batches = [rows[i:i+args.batch] for i in range(0, len(rows), args.batch)]
            pending = prefetch.submit(read_batch, batches[0])
            result = {}
            for idx in range(len(batches)):
                raw = pending.result()
                if idx+1 < len(batches):
                    pending = prefetch.submit(read_batch, batches[idx+1])
                pixels = raw.cuda(non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
                pixels = pixels.sub_(mean).div_(std).to(visual.conv1.weight.dtype)
                if idx == 0 and (not checks or chunk_id % 32 in (0, 1)):
                    items, check = readout(pixels, verify=True)
                    singleton = readout(pixels[:1])
                    single_out = method.reject_reference(singleton["native"], singleton["uniform"])
                    batch_out = method.reject_reference(items["native"][:1], items["uniform"][:1])
                    check["singleton_cosine"] = F.cosine_similarity(single_out, batch_out).item()
                    if check["singleton_cosine"] < 0.9999:
                        raise RuntimeError(f"Batch dependence check failed: {check}")
                    checks.append(check)
                else:
                    items = readout(pixels)
                for name, value in items.items():
                    result.setdefault(name, []).append(value.cpu())
            result = {name: torch.cat(parts) for name, parts in result.items()}
            if not all(torch.isfinite(t).all() for t in result.values()):
                raise FloatingPointError(f"Nonfinite features in {ready}")
            temp = dest.with_suffix(".part")
            torch.save({"features": result, "rows": rows, "signature": signature}, temp)
            temp.replace(dest)
            processed += len(rows)
            if chunk_id % 8 < args.workers:
                print("gpu", args.worker, "chunk", chunk_id, "rows", processed,
                      "seconds", round(time.monotonic()-start, 1), flush=True)
            chunk_id += args.workers
    after = parameter_hash(visual)
    if before != after or any(p.grad is not None for p in visual.parameters()):
        raise RuntimeError("The visual weights changed or gradients were recorded.")
    write_json(out / f"encoder-{args.worker}.json", {
        "device": torch.cuda.get_device_name(), "worker": args.worker, "batch": args.batch,
        "loader_threads": args.readers, "torch": str(torch.__version__), "rows_encoded": processed,
        "seconds_including_wait": time.monotonic()-start, "max_gpu_bytes": torch.cuda.max_memory_allocated(),
        "source_hash": code_hash, "checkpoint_sha256": checkpoint_hash, "parameter_sha256_before": before,
        "parameter_sha256_after": after, "checks": checks, "grad_enabled": torch.is_grad_enabled(),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", type=int, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--readers", type=int, default=2)
    run(parser.parse_args())
