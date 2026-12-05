"""Independently encode every image with the retrieval API and replay the two main rows."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from encode import load_pixels
from stage import digest, write_json
from tf_sbir.cls_patch_selectivity import reject_reference
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches
from tf_sbir.metrics import evaluate_batch
from tf_sbir.patch_delivery import PatchDelivery


class PixelFiles:
    def __init__(self, directory, names):
        self.directory = directory
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        return load_pixels(self.directory/self.names[index])


@torch.inference_mode()
def encode(out, checkpoint, worker, workers):
    model = PatchDelivery(checkpoint)
    mean = torch.tensor(CLIP_MEAN, device="cuda").view(1,3,1,1)
    std = torch.tensor(CLIP_STD, device="cuda").view(1,3,1,1)
    dest = out/"release-features"
    dest.mkdir(exist_ok=True)
    worst = [1.0, 1.0]
    chunks = json.loads((out/"staged.json").read_text())["chunks"]
    for chunk in range(worker, chunks, workers):
        names = json.loads((out/f"chunk-{chunk:04}.json").read_text())
        features = []
        for raw in threaded_batches(PixelFiles(out/"pixels", names), 128, 2, True):
            x = raw.cuda(non_blocking=True).permute(0,3,1,2).float().div_(255)
            features.append(torch.stack(model.encode_with_baseline((x-mean)/std), dim=1))
        encoded = torch.cat(features)
        archived = torch.load(out/"features"/f"{chunk:04}.pt", weights_only=True)
        assert names == archived["rows"]
        native = archived["features"]["native"].cuda()
        locked = reject_reference(native, archived["features"]["no_patch"].cuda())
        for i, other in enumerate((native, locked)):
            worst[i] = min(worst[i], F.cosine_similarity(encoded[:,i], other).min().item())
        temp = dest/f"{chunk:04}.partial"
        torch.save(encoded.cpu(), temp)
        temp.replace(dest/f"{chunk:04}.pt")
    write_json(out/f"release-encoder-{worker}.json", {"min_cosine_to_archive": worst, "worker": worker, "workers": workers})


@torch.inference_mode()
def score(out, split):
    split_dir = out/split
    rows = json.loads((split_dir/"rows.json").read_text())
    ready = json.loads((split_dir/"ready.json").read_text())
    assert digest("\n".join(rows).encode()) == ready["rows_sha256"]
    lookup = {name:i for i,name in enumerate(rows)}
    enc = torch.empty(len(rows), 2, 512)
    filled = 0
    for chunk in range(ready["through_chunk"]):
        names = json.loads((out/f"chunk-{chunk:04}.json").read_text())
        keep = [i for i,n in enumerate(names) if n in lookup]
        if keep:
            x = torch.load(out/"release-features"/f"{chunk:04}.pt", weights_only=True)
            enc[[lookup[names[i]] for i in keep]] = x[keep]
            filled += len(keep)
    assert filled == len(rows)
    categories = [name.split("/")[2] for name in rows]
    ids = {name:i for i,name in enumerate(dict.fromkeys(categories))}
    labels = torch.tensor([ids[name] for name in categories])
    nq = sum(name.split("/")[1]=="sketch" for name in rows)
    old = np.load(split_dir/"queries.npz")
    assert np.array_equal(labels[:nq].numpy(), old["class_id"])
    map_k, p_k = (200,200) if split == "sketchy_2" else (0,100)
    report, arrays = {}, {}
    for i,name in enumerate(("native", "patch_delivery")):
        x = enc[:,i].contiguous().cuda()
        gallery = x[nq:].T.contiguous()
        metrics = []
        for start in range(0,nq,128):
            sims = (x[start:min(start+128,nq)] @ gallery).cpu()
            pairs = list(zip(sims,labels[start:start+len(sims)],strict=True))
            metrics.append(evaluate_batch(pairs,labels[nq:],map_k,p_k))
        result = torch.cat(metrics).numpy()
        delta = result - old[name][:,:2]
        report[name] = {"mAP_pct": float(result[:,0].mean(dtype=np.float64)*100),
                        "precision_pct": float(result[:,1].mean(dtype=np.float64)*100),
                        "delta_mAP_pp": float(delta[:,0].mean(dtype=np.float64)*100),
                        "delta_precision_pp": float(delta[:,1].mean(dtype=np.float64)*100)}
        arrays[name] = result
    np.savez_compressed(split_dir/"full-replay.npz", **arrays)
    write_json(split_dir/"full-replay.json", report)
    print(split, report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--worker", type=int)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--splits", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.worker is not None:
        encode(args.out, args.checkpoint, args.worker, args.workers)
    else:
        for name in args.splits:
            score(args.out,name)
