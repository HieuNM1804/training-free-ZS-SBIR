"""Replay real images through the inference entry point and compare full-gallery AP."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from encode import load_pixels
from evaluate import load_split
from stage import digest, write_json
from tf_sbir.cls_patch_selectivity import reject_reference
from tf_sbir.data import CLIP_MEAN, CLIP_STD
from tf_sbir.metrics import evaluate_batch
import tf_sbir.patch_delivery as release


@torch.inference_mode()
def verify(out, split, model):
    fields, labels, nq, _, _ = load_split(out, split)
    rows = json.loads((out/split/"rows.json").read_text())
    rng = np.random.default_rng(42)
    queries = rng.choice(nq, size=64, replace=False)
    photos = rng.choice(len(rows)-nq, size=64, replace=False) + nq
    selected = np.r_[queries, photos]
    native = F.normalize(fields["native"].cuda(), dim=-1)
    locked = reject_reference(native, fields["no_patch"].cuda())
    pixels = torch.stack([load_pixels(out/"pixels"/rows[i]) for i in selected]).cuda()
    pixels = pixels.permute(0, 3, 1, 2).float().div_(255)
    mean = torch.tensor(CLIP_MEAN, device="cuda").view(1,3,1,1)
    std = torch.tensor(CLIP_STD, device="cuda").view(1,3,1,1)
    pixels = (pixels-mean)/std
    direct, output = model.encode_with_baseline(pixels)
    q_labels = labels[queries]
    map_k, p_k = (200, 200) if split == "sketchy_2" else (0, 100)
    archived = np.load(out/split/"queries.npz")
    report = {"queries": len(queries), "photos": len(photos), "seed": 42,
              "release_sha256": digest(Path(release.__file__).read_bytes()),
              "singleton_cosine": F.cosine_similarity(output[:1], model(pixels[:1])).item()}
    for name, new, previous in (("native", direct, native), ("patch_delivery", output, locked)):
        replay_cos = F.cosine_similarity(new, previous[selected])
        if replay_cos.min().item() < 0.9999:
            raise RuntimeError(f"Embeddings differ in {split}, {name}: {replay_cos.min()}")
        scores = (new[:len(queries)] @ previous[nq:].T.contiguous()).cpu()
        replay = evaluate_batch(list(zip(scores, q_labels, strict=True)), labels[nq:], map_k, p_k)
        delta = 100 * (replay-torch.from_numpy(archived[name][queries, :2]))
        report[name] = {"min_cosine": replay_cos.min().item(), "max_abs_coordinate_error": (new-previous[selected]).abs().max().item(),
                        "delta_sample_mAP_pp": delta[:,0].mean().item(), "max_abs_AP_pp": delta[:,0].abs().max().item(),
                        "delta_sample_precision_pp": delta[:,1].mean().item()}
    write_json(out/split/"release-check.json", report)
    print(split, report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("splits", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = release.PatchDelivery(args.checkpoint)
    for name in args.splits:
        verify(args.out, name, model)
