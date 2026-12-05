"""Reproduce the experiment on the connected Kaggle session with frozen CLIP."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[2]
MODULE = "experiments.text_visual_fusion"


def launch(out, name, args, gpu=None):
    env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1")
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    with (out / (name + ".log")).open("w") as log:
        subprocess.run([sys.executable, "-u", "-m", *map(str, args)], check=True,
                       cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)


def run(out, inputs, checkpoint, resume, diagnostics):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    evaluation = out / "evaluation"
    n_gpus = torch.cuda.device_count()
    if n_gpus == 0:
        raise RuntimeError("This run requires a CUDA GPU.")
    if not (resume and (out / "staged.json").exists()):
        if inputs is None:
            raise ValueError("Provide --inputs with sketchy/Sketchy and tuberlin underneath.")
        launch(out, "stage", ["experiments.cls_patch_selectivity.stage", "--inputs", inputs, "--out", out])
    complete = [out / f"encoder-{i}.json" for i in range(n_gpus)]
    if not (resume and all(p.exists() for p in complete)):
        if checkpoint is None:
            raise ValueError("Provide --checkpoint with the original ViT-B-32.pt.")
        with ThreadPoolExecutor(n_gpus) as pool:
            futures = [pool.submit(launch, out, f"encode-{i}", [MODULE+".encode", "--out", out,
                                   "--checkpoint", checkpoint, "--workers", n_gpus, "--worker", i], i)
                       for i in range(n_gpus)]
            for f in futures:
                f.result()
    if not (resume and (evaluation / "lock.json").exists()):
        launch(out, "eval-seen", [MODULE+".evaluate", "--out", out, "--split", "seen"], 0)
    lock = json.loads((evaluation / "lock.json").read_text())
    print("Selected using seen only", lock["primary"], flush=True)
    splits = ["sketchy_1", "sketchy_2", "tuberlin"]
    # Ext-1 has the most expensive all-gallery ranking. Give the next idle GPU the other work.
    jobs = [["sketchy_1"], ["sketchy_2", "tuberlin"]] if n_gpus == 2 else [
        splits[i::n_gpus] for i in range(min(n_gpus, len(splits)))]

    def worker(i, group):
        for split in group:
            if not (resume and (evaluation / f"{split}.json").exists()):
                launch(out, "eval-"+split, [MODULE+".evaluate", "--out", out, "--split", split], i)
            if diagnostics and not (resume and (evaluation / f"{split}-matches.json").exists()):
                launch(out, "matches-"+split, [MODULE+".diagnose", "--out", out, "--split", split], i)

    with ThreadPoolExecutor(n_gpus) as pool:
        futures = [pool.submit(worker, i, group) for i, group in enumerate(jobs)]
        for f in futures:
            f.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--diagnostics", action="store_true")
    opts = parser.parse_args()
    run(opts.out, opts.inputs, opts.checkpoint, opts.resume, opts.diagnostics)
