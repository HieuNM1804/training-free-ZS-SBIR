"""Materialize the same two visual measurements for original sketch and photo rows."""

import argparse
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from experiments.patch_evidence_cancellation import capture as old
from experiments.text_visual_fusion import encode, evaluate
from tf_sbir import depiction_cross_moments as method
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches
from tf_sbir.text_visual_fusion import CHECKPOINT_SHA, VisualReadouts


ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "moments"
EXACT = Path("/kaggle/working/patch-evidence-cancellation/local-evidence")
SKETCH_PARTS = Path("/kaggle/working/patch-cue-coupling/patch-values")


def signature():
    return encode.sha(__file__) + encode.sha(method.__file__) + old.signature()


@torch.inference_mode()
def run(worker):
    started = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    DEST.mkdir(exist_ok=True)
    metadata = evaluate.read(old.REF / "anchors.json")
    assert metadata["rows"] == metadata["original"] == 4096 and metadata["rows_excluded"] == 0
    assert encode.sha(old.REF / "anchors.pt") == metadata["bank_sha256"]
    anchors = torch.load(old.REF / "anchors.pt", mmap=True, weights_only=True)
    nu, nv = method.axes(anchors["native"]), method.axes(anchors["patch"])
    wanted = {p for s in ("sketchy_1", "sketchy_2") for p in evaluate.read(old.CACHE / s / "rows.json")}
    through = max(evaluate.read(old.CACHE / s / "ready.json")["through_chunk"] for s in ("sketchy_1", "sketchy_2"))
    ck = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    reader = VisualReadouts(ck)
    mu = torch.tensor(CLIP_MEAN, device="cuda").view(1, 3, 1, 1)
    sd = torch.tensor(CLIP_STD, device="cuda").view(1, 3, 1, 1)
    count, low, error = 0, 1., 0.
    for n in range(worker, through, 2):
        all_paths = evaluate.read(old.CACHE / f"chunk-{n:04}.json")
        used = [j for j, p in enumerate(all_paths) if p in wanted]
        if not used:
            continue
        f = DEST / f"{n:04}.pt"
        sig = (encode.rows_digest([all_paths[k] for k in used]), signature(), metadata["bank_sha256"])
        if f.exists():
            pack = torch.load(f, mmap=True, weights_only=True)
            assert tuple(pack["signature"]) == sig
            count += len(used)
            low = min(low, pack["low"])
            error = max(error, pack["error"])
            continue
        full = torch.load(old.CACHE / "features" / f"{n:04}.pt", mmap=True, weights_only=True)["fields"]
        exact = torch.load(EXACT / f"{n:04}.pt", mmap=True, weights_only=True)
        assert tuple(exact["signature"]) == (encode.rows_digest(all_paths), old.signature())
        x = exact["fields"]
        positions = {r: j for j, r in enumerate(used)}
        storage = {}
        current_low, current_err = 1., 0.
        def store(ids, parts):
            nonlocal current_low, current_err
            native = full["native"][ids].cuda()
            patch = full["patch"][ids].cuda()
            recon = F.normalize(parts.sum(1), dim=1)
            current_low = min(current_low, float((recon * patch).sum(1).min()))
            assert current_low > .99999
            values = method.describe(native, patch, parts, x["directions"][ids].cuda().float(),
                                     x["mass"][ids].cuda(), x["variation"][ids].cuda(), nu, nv)
            for key, val in values.items():
                compact = val.half()
                assert compact.isfinite().all()
                rel = (compact.float() - val).flatten(1).norm(dim=1) / val.flatten(1).norm(dim=1).clamp_min(1e-10)
                current_err = max(current_err, float(rel.max()))
                assert current_err < .001
                if key not in storage:
                    storage[key] = torch.empty((len(used), *val.shape[1:]), dtype=compact.dtype)
                storage[key][[positions[r] for r in ids]] = compact.cpu()
        sketch = [j for j in used if all_paths[j].split("/")[1] == "sketch"]
        if sketch:
            cache = torch.load(SKETCH_PARTS / f"{n:04}.pt", mmap=True, weights_only=True)
            assert cache["signature"][0] == encode.rows_digest([all_paths[k] for k in cache["positions"]])
            assert cache["signature"][1] == "44004bd34786360bbb1defbab5f965c086bb770fe65dd45cc1d150ad19f351f4" + old.signature()
            lookup = {r: j for j, r in enumerate(cache["positions"])}
            for i in range(0, len(sketch), 48):
                ids = sketch[i:i + 48]
                store(ids, cache["values"][[lookup[j] for j in ids]].cuda())
        photo = [j for j in used if all_paths[j].split("/")[1] == "photo"]
        if photo:
            pixels = encode.Pixels(old.CACHE / "pixels", [all_paths[j] for j in photo])
            offset = 0
            for raw in threaded_batches(pixels, 48, 2, True):
                img = raw.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float() / 255.
                _, native, _, parts, _ = old.method.decompose(reader, (img - mu) / sd)
                ids = photo[offset:offset + len(raw)]
                current_low = min(current_low, float((native * full["native"][ids].cuda()).sum(1).min()))
                store(ids, parts / parts.sum(1).norm(dim=1)[:, None, None])
                offset += len(raw)
            assert offset == len(photo)
        tmp = f.with_suffix(".partial")
        torch.save({"fields": storage, "positions": used, "signature": sig, "low": current_low, "error": current_err}, tmp)
        tmp.replace(f)
        count += len(used)
        low = min(low, current_low)
        error = max(error, current_err)
        if n % 16 < 2:
            print(n, count, low, error, flush=True)
    encode.write_json(DEST / f"worker-{worker}.json", {"rows": count, "low": low, "error": error, "source": signature(),
                      "checkpoint": CHECKPOINT_SHA, "bank": metadata["bank_sha256"], "hardware": torch.cuda.get_device_name(),
                      "seconds": time.monotonic() - started})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=(0, 1), type=int, required=True)
    run(parser.parse_args().worker)
