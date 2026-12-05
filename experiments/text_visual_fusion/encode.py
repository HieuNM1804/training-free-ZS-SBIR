"""Distribute image encoding over GPUs using the repository's staged KD-SBIR manifest."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

import tf_sbir.text_visual_fusion as fusion
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows_digest(rows):
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


class Pixels:
    def __init__(self, root, rows):
        self.root, self.rows = root, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        with Image.open(self.root / self.rows[i]) as im:
            return torch.from_numpy(np.array(im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)))


@torch.inference_mode()
def run(out, checkpoint, rank, workers, batch):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    reader = fusion.VisualReadouts(checkpoint)
    mu = torch.tensor(CLIP_MEAN, device="cuda").view(1,3,1,1)
    sd = torch.tensor(CLIP_STD, device="cuda").view(1,3,1,1)
    dest = out / "features"
    dest.mkdir(exist_ok=True)
    code = sha(fusion.__file__) + sha(__file__)
    n = rank
    processed = 0
    min_cos, max_err = 1., 0.
    started = time.monotonic()
    while True:
        manifest = out / f"chunk-{n:04}.json"
        if not manifest.exists():
            if (out/"staged.json").exists() and n >= json.loads((out/"staged.json").read_text())["chunks"]:
                break
            time.sleep(1)
            continue
        rows = json.loads(manifest.read_text())
        file = dest / f"{n:04}.pt"
        signature = (rows_digest(rows), code, fusion.CHECKPOINT_SHA)
        if file.exists():
            assert tuple(torch.load(file, weights_only=True, mmap=True)["signature"]) == signature
            n += workers
            continue
        buffers = {}
        dataset = Pixels(out/"pixels", rows)
        for j,raw in enumerate(threaded_batches(dataset,batch,2,True)):
            x = raw.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float().div_(255)
            x = (x-mu)/sd
            fields = reader(x)
            if j == 0 and (processed == 0 or n % 32 < workers):
                original = F.normalize(reader.visual(x), dim=-1)
                min_cos = min(min_cos,(original*fields["native"]).sum(-1).min().item())
                max_err = max(max_err,(original-fields["native"]).abs().max().item())
                assert min_cos > .99999
            for key,tensor in fields.items():
                buffers.setdefault(key,[]).append(tensor.cpu())
        values = {k:torch.cat(v) for k,v in buffers.items()}
        assert all(torch.isfinite(v).all() and (v.norm(dim=-1)-1).abs().max()<2e-5 for v in values.values())
        tmp = file.with_suffix(".partial")
        torch.save({"fields":values, "signature":signature},tmp)
        tmp.replace(file)
        processed += len(rows)
        if n % 12 < workers:
            print("GPU",rank,"chunk",n,"rows",processed,"seconds",round(time.monotonic()-started,1),flush=True)
        n += workers
    assert all(not p.requires_grad and p.grad is None for p in reader.visual.parameters())
    write_json(out/f"encoder-{rank}.json",{"worker":rank,"rows":processed,"seconds":time.monotonic()-started,
        "device":torch.cuda.get_device_name(),"batch":batch,"precision":"float32","min_native_cos":min_cos,
        "max_native_abs_error":max_err,"implementation":code,"checkpoint":fusion.CHECKPOINT_SHA,
        "parameters_on_load":fusion.FULL_MODEL_SHA,"max_gpu_bytes":torch.cuda.max_memory_allocated()})


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--worker",type=int,required=True)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--batch",type=int,default=96)
    a=p.parse_args()
    run(a.out,a.checkpoint,a.worker,a.workers,a.batch)
