"""Time only frozen visual encoder reads, with input tensors already on the Kaggle L4."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from images import Images, data, p, splits


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda")
    checkpoint = Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt")
    model = torch.jit.load(str(checkpoint), map_location=device).eval()
    paths = sorted(f for c in sorted(splits["sketchy_1"])
                   for f in (data/"sketch"/c).iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
    ids = np.random.default_rng(42).choice(len(paths), size=192, replace=False)
    batch = torch.stack([Images(paths)[int(i)] for i in ids]).to(device, dtype=torch.float16)
    sizes = (1, 2, 3, 7, 192)
    rows = {}
    for n in sizes:
        inputs = batch[:n]
        for _ in range(8):
            normalize(model.encode_image(inputs).float(), dim=1)
        torch.cuda.synchronize()
        pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(40)]
        for start, end in pairs:
            start.record()
            normalize(model.encode_image(inputs).float(), dim=1)
            end.record()
        torch.cuda.synchronize()
        elapsed = np.array([a.elapsed_time(b) for a,b in pairs])
        median = float(np.median(elapsed))
        rows[n] = {"p10_ms":float(np.percentile(elapsed, 10)), "median_ms":median,
                   "p90_ms":float(np.percentile(elapsed, 90)), "images_per_second":1000*n/median}
    with checkpoint.open("rb") as f:
        digest=hashlib.file_digest(f, "sha256").hexdigest()
    report = {"gpu":torch.cuda.get_device_name(), "visible_gpu":os.environ.get("CUDA_VISIBLE_DEVICES"),
              "torch":str(torch.__version__), "cuda":str(torch.version.cuda), "checkpoint_sha256":digest,
              "code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "rows":rows,
              "seed":42, "iterations":40, "warmup":8, "input_shape":list(batch.shape[1:]),
              "timing":"CUDA events, original RGB sketches, preloaded GPU FP16 tensors, encoded and L2 normalized"}
    (p/"measurement-budget-encoder-cost.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
