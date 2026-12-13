"""Replay all sketches through the public pixel API with the unchanged independently encoded photos."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.layernorm_fiber import common, confirm, independent
from experiments.local_lexical_agreement import full
from tf_sbir import local_agreement_retrieval as api
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches


data = common.data


def sources():
    return {**independent.sources(), **full.sources(), **common.sources(Path(__file__), Path(api.__file__))}


@torch.inference_mode()
def run(split):
    data.setup()
    cache = common.capture.CACHE
    rows = data.evaluate.read(cache / split / "rows.json")
    paths = {role: sorted(p for p in rows if p.split("/")[1] == role) for role in ("sketch", "photo")}
    total = data.evaluate.read(cache / split / "ready.json")["through_chunk"]
    record = data.OUT / f"local-full-{split}.json"
    reference = data.evaluate.read(record)
    assert reference["sources"] == full.sources() and reference["primary"] == full.PRIMARY
    for role, items in paths.items():
        historical = ["/kaggle/working/clip-rank/" + p.split("/", 1)[0] + "/input/" + p.split("/", 1)[1] for p in items]
        assert data.encode.rows_digest(historical) == reference["coverage"][role]["path_sha256"]
    ck = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    model = api.LocalAgreementRetrieval(ck, data.base.REF / "anchors.pt")
    _, photos = independent.load({"sketch": [], "photo": paths["photo"]}, total)
    photo_error = independent.verify_batch(model, paths["photo"], "photo", photos)
    mean = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    sketches = data.encode.Pixels(cache / "pixels", paths["sketch"])
    outputs = defaultdict(list)
    for batch in threaded_batches(sketches, 48, 2, True):
        pixels = batch.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float() / 255
        for k, v in model.encode((pixels - mean) / sd, "sketch").items():
            outputs[k].append(v.cpu())
    q = {k: torch.cat(v).cuda() for k, v in outputs.items()}
    sketch_error = independent.verify_batch(model, paths["sketch"], "sketch", q)
    labels = {role: torch.tensor([reference["classes"].index(p.split("/")[2]) for p in items])
              for role, items in paths.items()}
    ql, gl = labels["sketch"], labels["photo"]
    metric = (200, 200) if split == "sketchy_2" else (0, 100)
    assert (len(ql), len(gl)) == confirm.COUNTS[split]
    hist = []
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        row = model.scores({k: v[sl] for k, v in q.items()}, photos).cpu()
        hist.append(data.evaluate.evaluate_batch(list(zip(row, ql[sl], strict=True)), gl, *metric))
    score = torch.cat(hist).numpy()
    assert data.encode.sha(record.with_suffix(".npz")) == reference["npz_sha256"]
    with np.load(record.with_suffix(".npz")) as baseline:
        np.testing.assert_array_equal(ql.numpy(), baseline["class_id"])
        diff = score.astype(float) - baseline[full.PRIMARY]
    dst = data.OUT / f"pixel-{split}.npz"
    np.savez_compressed(dst, scores=score, class_id=ql.numpy(), query_index=np.arange(len(ql)))
    report = dict(split=split, sources=sources(), queries=len(ql), photos=len(gl), seed=42,
                  hardware=torch.cuda.get_device_name(), coverage=reference["coverage"], bank=reference["bank"],
                  scores=(100 * score.mean(0, dtype=float)).tolist(), reference=data.encode.sha(record),
                  singleton=[sketch_error, photo_error], maximum_absolute_delta=np.abs(diff).max(0).tolist(),
                  mean_absolute_delta=np.abs(diff).mean(0).tolist(), delta_pp=(100 * diff.mean(0)).tolist(),
                  npz_sha256=data.encode.sha(dst))
    data.encode.write_json(dst.with_suffix(".json"), report)
    print(split, report["scores"], report["delta_pp"], report["singleton"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=tuple(confirm.COUNTS))
    run(p.parse_args().split)
