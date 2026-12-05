"""Keep the individual value contributions whose sum gives the frozen visual descriptor."""

import argparse
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from experiments.patch_evidence_cancellation import capture as source
from experiments.text_visual_fusion import encode, evaluate
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches
from tf_sbir.text_visual_fusion import CHECKPOINT_SHA, VisualReadouts


ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "patch-values"
EXACT = Path("/kaggle/working/patch-evidence-cancellation/local-evidence")


def signature():
    return encode.sha(__file__) + source.signature()


@torch.inference_mode()
def run(worker):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = time.monotonic()
    path = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    model = VisualReadouts(path)
    wanted = {p for split in ("sketchy_1", "sketchy_2") for p in evaluate.read(source.CACHE / split / "rows.json")
              if p.split("/")[1] == "sketch"}
    through = max(evaluate.read(source.CACHE / s / "ready.json")["through_chunk"] for s in ("sketchy_1", "sketchy_2"))
    mean = torch.tensor(CLIP_MEAN, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device="cuda").view(1, 3, 1, 1)
    low = 1.
    maximum_error = 0.
    count = 0
    DEST.mkdir(exist_ok=True)
    for n in range(worker, through, 2):
        all_paths = evaluate.read(source.CACHE / f"chunk-{n:04}.json")
        ids = [i for i, p in enumerate(all_paths) if p in wanted]
        if not ids:
            continue
        paths = [all_paths[i] for i in ids]
        sig = (encode.rows_digest(paths), signature())
        f = DEST / f"{n:04}.pt"
        if f.exists():
            old = torch.load(f, mmap=True, weights_only=True)
            assert tuple(old["signature"]) == sig
            low = min(low, old["min_cosine"])
            maximum_error = max(maximum_error, old["max_error"])
            count += len(ids)
            continue
        original = torch.load(source.CACHE / "features" / f"{n:04}.pt", weights_only=True, mmap=True)["fields"]
        rows = encode.Pixels(source.CACHE / "pixels", paths)
        values = []
        chunk_low, chunk_max, offset = 1., 0., 0
        for pixels in threaded_batches(rows, 48, 2, True):
            x = pixels.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float() / 255.
            _, u, _, parts, _ = source.method.decompose(model, (x - mean) / std)
            selected = ids[offset:offset + len(x)]
            patch = F.normalize(parts.sum(1), dim=1)
            target = original["patch"][selected].cuda()
            chunk_low = min(chunk_low, float((patch * target).sum(1).min()),
                            float((u * original["native"][selected].cuda()).sum(1).min()))
            chunk_max = max(chunk_max, float((patch - target).abs().max()))
            values.append((parts / parts.sum(1).norm(dim=1)[:, None, None]).cpu())
            offset += len(x)
        assert offset == len(ids) and chunk_low > .99999 and chunk_max < 1e-5
        temp = f.with_suffix(".partial")
        torch.save({"signature": sig, "positions": ids, "values": torch.cat(values),
                    "min_cosine": chunk_low, "max_error": chunk_max}, temp)
        temp.replace(f)
        low = min(low, chunk_low)
        maximum_error = max(maximum_error, chunk_max)
        count += len(ids)
        if n % 20 < 2:
            print(worker, n, count, flush=True)
    encode.write_json(DEST / f"worker-{worker}.json", {"source": signature(), "checkpoint": CHECKPOINT_SHA,
                      "rows_encoded": count, "min_cosine": low, "max_error": maximum_error,
                      "seconds": time.monotonic() - start, "hardware": torch.cuda.get_device_name()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worker", type=int, choices=(0, 1), required=True)
    run(p.parse_args().worker)
