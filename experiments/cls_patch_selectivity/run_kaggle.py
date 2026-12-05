"""Reproduce the seen lock, official retrieval metrics and diagnostic controls."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def main(args):
    gpu_count = torch.cuda.device_count()
    if not gpu_count:
        raise RuntimeError("This experiment requires a Kaggle GPU runtime.")
    gpu_ids = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(gpu_count)))).split(",")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    inputs = args.inputs or next(Path("/kaggle/input").glob("*/*/sketchy")).parent
    ck = args.checkpoint or next(Path("/kaggle/input").glob("*/*/clipvit32/ViT-B-32.pt"))
    env = dict(os.environ, PYTHONPATH=str(REPO), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def start(script, log_name, options, gpu=None):
        child_env = env if gpu is None else dict(env, CUDA_VISIBLE_DEVICES=gpu_ids[gpu])
        command = [sys.executable, "-u", str(HERE / script), "--out", str(out), *map(str, options)]
        with (out / log_name).open("a") as log:
            return subprocess.Popen(command, cwd=REPO, env=child_env, stdout=log, stderr=subprocess.STDOUT)

    def finish(proc):
        if proc.wait():
            raise RuntimeError(f"Failed {proc.args}. See logs in {out}.")

    jobs = []
    try:
        jobs.append(start("stage.py", "stage.log", ["--inputs", inputs, "--io-threads", 48]))
        for gpu in range(gpu_count):
            jobs.append(start("encode.py", f"encode-{gpu}.log", ["--checkpoint", ck, "--worker", gpu,
                              "--workers", gpu_count, "--batch", args.batch], gpu))
        while any(proc.poll() is None for proc in jobs):
            if any(proc.returncode not in (None, 0) for proc in jobs):
                raise RuntimeError(f"Staging or encoding failed. See logs in {out}.")
            time.sleep(1)
        for proc in jobs:
            finish(proc)
    finally:
        for proc in jobs:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
    finish(start("evaluate.py", "eval-seen.log", ["seen"], 0))
    lock = json.loads((out / "lock.json").read_text())
    print("Seen-only choice:", lock["choice"], flush=True)

    def score(item):
        split, gpu = item
        finish(start("evaluate.py", f"eval-{split}.log", [split], gpu))
        if lock["choice"] == "patch_delivery":
            finish(start("diagnostics.py", f"diagnostics-{split}.log", ["--checkpoint", ck, split], gpu))
        print("Completed", split, flush=True)

    schedules = [("sketchy_1", 0), ("sketchy_2", min(1, gpu_count-1)), ("tuberlin", min(2, gpu_count-1))]
    with ThreadPoolExecutor(max_workers=min(3, gpu_count + int(gpu_count > 1))) as pool:
        list(pool.map(score, schedules))
    if lock["choice"] == "patch_delivery":
        finish(start("diagnostics.py", "diagnostics-seen.log", ["--checkpoint", ck, "seen"], 0))
        if args.full_replay:
            def reencode(gpu):
                finish(start("full_replay.py", f"release-encode-{gpu}.log", [
                    "--checkpoint", ck, "--worker", gpu, "--workers", gpu_count], gpu))

            def rescore(item):
                split, gpu = item
                finish(start("full_replay.py", f"full-{split}.log", ["--splits", split], gpu))

            with ThreadPoolExecutor(max_workers=gpu_count) as pool:
                list(pool.map(reencode, range(gpu_count)))
                list(pool.map(rescore, [*schedules, ("seen", 0)]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/cls-patch-selectivity-replay"))
    parser.add_argument("--inputs", type=Path, help="Directory containing sketchy/Sketchy and tuberlin")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--full-replay", action="store_true", help="Repeat both main rows with the inference API")
    main(parser.parse_args())
