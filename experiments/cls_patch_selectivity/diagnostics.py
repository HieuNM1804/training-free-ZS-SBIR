"""Evaluate the fixed Patch delivery mechanism against angle-matched controls."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch
from torch.nn import functional as F

from encode import CHECKPOINT_SHA256
from evaluate import load_split, paired_interval, source_hashes
from stage import write_json
from tf_sbir.cls_patch_selectivity import FinalPatchReadout, matched_angle, reject_reference
from tf_sbir.data import CLIP_MEAN, CLIP_STD
from tf_sbir.metrics import evaluate_batch


def reference_canvas(ck):
    with ck.open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == CHECKPOINT_SHA256
    visual = torch.jit.load(str(ck), map_location="cpu").visual.eval().cuda()
    mean = torch.tensor(CLIP_MEAN, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device="cuda").view(1, 3, 1, 1)
    pixels = ((torch.ones(1, 3, 224, 224, device="cuda") - mean) / std).to(visual.conv1.weight.dtype)
    ref = FinalPatchReadout(visual)(pixels)["no_patch"]
    return F.normalize(ref, dim=-1)


def geometry(vectors, labels, nq):
    """Class-balanced cosine gaps. Within-domain positive pairs exclude self."""
    centroids, within = [], []
    for block, ids in ((vectors[:nq], labels[:nq]), (vectors[nq:], labels[nq:])):
        means, same = [], []
        for c in torch.unique(ids):
            v = block[ids == c].double()
            n = len(v)
            if n <= 1:
                raise ValueError("Two images per class and domain are required.")
            total = v.sum(0)
            means.append(total / n)
            same.append((total.square().sum() - v.square().sum()) / (n * (n - 1)))
        means = torch.stack(means)
        mat = means @ means.T
        off = ~torch.eye(len(mat), dtype=torch.bool, device=mat.device)
        within.append((torch.stack(same).mean() - mat[off].mean()).item())
        centroids.append(means)
    cross = centroids[0] @ centroids[1].T
    cross_margin = (cross.diag().mean() - cross[off].mean()).item()
    offset = (centroids[0].mean(0) - centroids[1].mean(0)).norm().item()
    return {"sketch_sketch_gap": within[0], "photo_photo_gap": within[1], "sketch_photo_gap": cross_margin,
            "cross_to_mean_within_gap": 2 * cross_margin / sum(within), "domain_mean_distance": offset}


def examples(out, rows, nq, native_indices, changed_indices):
    """Show the first two disjoint queries per direction under seed-42 path hashing."""
    records = []
    for i, (a, b) in enumerate(zip(native_indices, changed_indices, strict=True)):
        q, old, new = rows[i], rows[nq+int(a)], rows[nq+int(b)]
        category = lambda s: s.split("/")[2]
        correct_before, correct_after = category(old) == category(q), category(new) == category(q)
        if correct_before == correct_after:
            continue
        records.append({"query": q, "native": old, "method": new, "repair": correct_after})
    records.sort(key=lambda r: hashlib.sha256(("42/" + r["query"]).encode()).digest())
    selected = [r for flag in (True, False) for r in [v for v in records if v["repair"] == flag][:2]]
    if not selected:
        return {"repairs": 0, "regressions": 0, "examples": []}
    try:
        font = ImageFont.truetype("LiberationSans-Regular.ttf", 17)
        bold = ImageFont.truetype("LiberationSans-Bold.ttf", 18)
    except OSError:
        font, bold = ImageFont.load_default(size=17), ImageFont.load_default(size=18)
    width, height = 235, 191
    canvas = Image.new("RGB", (3*width, 55+height*len(selected)), "white")
    draw = ImageDraw.Draw(canvas)
    for col, name in enumerate(("Sketch", "Baseline 2 · top 1", "Block 12 · top 1")):
        draw.text((12+width*col, 12), name, font=bold, fill="#21323b")
    for i, record in enumerate(selected):
        y = 48 + i*height
        for j, key in enumerate(("query", "native", "method")):
            path = record[key]
            with Image.open(out/"pixels"/path) as img:
                thumb = ImageOps.contain(img.convert("RGB"), (width-16, height-44))
            x = j*width + (width-thumb.width)//2
            canvas.paste(thumb, (x, y))
            color = "#20303b" if j == 0 else ("#176d50" if path.split("/")[2] == record["query"].split("/")[2] else "#9d302a")
            draw.text((j*width+12,y+height-38), path.split("/")[2].replace("_"," "), fill=color, font=font)
        draw.line((8,y+height-8,3*width-8,y+height-8),fill="#d4dcdb",width=1)
    canvas.save(out/"sketchy_1"/"top1-examples.jpg", quality=90)
    return {"repairs": sum(r["repair"] for r in records), "regressions": sum(not r["repair"] for r in records),
            "examples": selected}


@torch.inference_mode()
def run(out, split, white):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    lock = json.loads((out/"lock.json").read_text())
    assert lock["choice"] == "patch_delivery" and lock["source_sha256"] == source_hashes()
    fields, labels, nq, _, _ = load_split(out, split)
    u = F.normalize(fields["native"].cuda(), dim=-1)
    r = F.normalize(fields["no_patch"].cuda(), dim=-1)
    target = reject_reference(u, r)
    native_alpha = (u*r).sum(1)
    modes = {"native": u, "patch_delivery": target,
             "matched_white": matched_angle(u, white.expand_as(u), target),
             "matched_permutation": matched_angle(u, F.normalize(fields["permuted"].cuda(), dim=-1), target)}
    split_dir = out/split
    archived = np.load(split_dir/"queries.npz")
    target_ap = torch.from_numpy(archived["patch_delivery"][:, 0].copy())
    map_k, p_k = (200, 200) if split == "sketchy_2" else (0, 100)
    report = {"source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "mean_native_no_patch_cosine": {"sketch": native_alpha[:nq].mean().item(),
                                              "photo": native_alpha[nq:].mean().item()},
              "geometry": {}, "controls": {}}
    indices = {}
    arrays = {}
    for name, x in modes.items():
        report["geometry"][name] = geometry(x, labels.cuda(), nq)
        control = name.startswith("matched")
        if not control and split != "sketchy_1":
            continue
        rows, top = [], []
        g = x[nq:].T.contiguous()
        for lo in range(0, nq, 128):
            scores = x[lo:min(lo+128,nq)] @ g
            if control:
                pairs = list(zip(scores.cpu(), labels[lo:lo+len(scores)], strict=True))
                rows.append(evaluate_batch(pairs, labels[nq:], map_k, p_k))
            else:
                top.append(scores.argmax(1).cpu())
        if control:
            t = torch.cat(rows)
            delta = target_ap - t[:, 0]
            arrays[name] = t.numpy()
            report["controls"][name] = {"mAP_pct": t[:, 0].mean().item()*100, "precision_pct": t[:, 1].mean().item()*100,
                "locked_minus_control_pp": delta.mean().item()*100, "ci_pp": paired_interval(delta, labels[:nq]),
                "max_angle_cosine_error": ((x*u).sum(1)-(target*u).sum(1)).abs().max().item()}
        else:
            indices[name] = torch.cat(top).numpy()
    if split == "sketchy_1":
        report["actual_top1_changes"] = examples(out, json.loads((split_dir/"rows.json").read_text()),
                                                 nq, indices["native"], indices["patch_delivery"])
    np.savez_compressed(split_dir/"controls.npz", **arrays, **indices)
    write_json(split_dir/"diagnostics.json", report)
    print("finished diagnostics", split, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("splits", nargs="+")
    args = parser.parse_args()
    with torch.inference_mode():
        white = reference_canvas(args.checkpoint)
        for split in args.splits:
            run(args.out, split, white)
