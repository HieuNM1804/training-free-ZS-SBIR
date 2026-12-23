"""Probe held-word predictability of spatial responses on fixed semantic-baseline pairs."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from gain_budget import all_paths, sha, source_ids
from geometry import p, read
from images import Images


def stable_id(photo, marker):
    path = Path(photo)
    return hashlib.sha256(f"42/{path.parent.name}/{path.stem}/{marker}".encode()).digest()


def get_panel(photo_paths, sketch_paths, truth, own, shard):
    rng = np.random.default_rng(42)
    by_subject = defaultdict(list)
    for i, source in enumerate(own.tolist()):
        by_subject[source].append(i)
    rows = []
    for label in np.unique(truth):
        positives = [k for k, ids in by_subject.items() if truth[ids[0]] == label]
        positives.sort(key=lambda j: stable_id(photo_paths[j], "source"))
        others = [k for k, ids in by_subject.items() if truth[ids[0]] != label]
        if len(positives) < 64:
            raise ValueError("Not enough distinct sources")
        for j, source in enumerate(positives[:64]):
            sk = min(by_subject[source], key=lambda i: stable_id(sketch_paths[i], "redraw"))
            peer = positives[(j + 1) % len(positives)]
            unrelated = int(rng.choice(others))
            if j % 2 == shard:
                rows.append({"q": sk, "cls": int(label), "source": source, "peer": peer, "unrelated": unrelated})
    return rows


def freeze_pairs(rows, q0, qf, v, drawing, photo, tau, truth, labels):
    bank = (tau * (v @ photo.T)).softmax(1)
    same = torch.as_tensor(labels, device=v.device)
    for k in range(0, len(rows), 128):
        batch = rows[k:k+128]
        ids = [r["q"] for r in batch]
        queries = ((tau * (q0[ids] @ drawing.T)).softmax(1) + (tau * (qf[ids] @ drawing.T)).softmax(1)) / 2
        scores = queries @ bank.T
        source = torch.tensor([r["source"] for r in batch], device=v.device)
        scores.scatter_(1, source[:, None], -torch.inf)
        top, order = scores.topk(200)
        hit = same[order] == torch.as_tensor(truth[ids], device=v.device)[:, None]
        switch = (hit[:, :-1] != hit[:, 1:]) & (top[:, :-1] > top[:, 1:])
        put = switch.any(1).tolist()
        first = switch.int().argmax(1).tolist()
        order, hit = order.cpu(), hit.cpu()
        for i, row in enumerate(batch):
            if not put[i]:
                continue
            j = first[i]
            correct_first = bool(hit[i, j])
            pos, neg = order[i, j:j+2].tolist()
            if not correct_first:
                pos, neg = neg, pos
            if pos == row["source"] or neg == row["source"]:
                raise ValueError("Exact source in hard diagnostic")
            row.update(pos=pos, neg=neg, rank=j+1, correct_first=correct_first)


def quadrant_scores(model, paths, ids, vocab):
    loader = DataLoader(Images([paths[i] for i in ids]), batch_size=48, shuffle=False,
                        num_workers=4, pin_memory=True, prefetch_factor=2)
    encoded = []
    for raster in loader:
        x = raster.cuda(non_blocking=True)
        n, c, h, w = x.shape
        quadrants = x.reshape(n, c, 2, h//2, 2, w//2).permute(0, 2, 4, 1, 3, 5)
        views = F.interpolate(quadrants.reshape(n*4, c, h//2, w//2), size=(h, w),
                              mode="bilinear", align_corners=False)
        unit = F.normalize(model.encode_image(views.half()).float(), dim=1)
        encoded.append((unit @ vocab.T).reshape(n, 4, -1).transpose(1, 2).contiguous().cpu())
    return torch.cat(encoded), {key: pos for pos, key in enumerate(ids)}


def predictability(a, b, raw_a, raw_b, folds):
    """Fraction of residual squared error explained by the opposite image, averaged over directions."""
    mean_a, mean_b = a.mean(2, keepdim=True), b.mean(2, keepdim=True)
    basis = torch.cat((torch.ones_like(mean_a), raw_a[:, :, None], raw_b[:, :, None], mean_a, mean_b), 2)
    ca, cb = a - mean_a, b - mean_b
    values = []
    for train, test in (folds, folds[::-1]):
        inverse = torch.linalg.pinv(basis[:, train])
        def residual(z):
            beta = inverse @ z[:, train]
            return z - basis @ beta
        ra, rb = residual(ca), residual(cb)
        for x, y in ((ra, rb), (rb, ra)):
            pred = x[:, test] @ (torch.linalg.pinv(x[:, train], rtol=1e-8) @ y[:, train])
            error = (pred - y[:, test]).square().sum((1, 2))
            target = y[:, test].square().sum((1, 2))
            if (target < 1e-16).any():
                raise ValueError("Degenerate test contrast")
            values.append(1 - error/target)
    return torch.stack(values).mean(0)


@torch.inference_mode()
def main(split, shard):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    cls = json.loads((p / "classes.json").read_bytes())[split]
    yn, v, _ = read("photo")
    sn, x, flip = read("sketch")
    gi = [i for i, name in enumerate(yn) if name in cls]
    qi = [i for i, name in enumerate(sn) if name in cls]
    photos_all, sketches_all = all_paths("photo"), all_paths("sketch")
    photos, sketches = [photos_all[i] for i in gi], [sketches_all[i] for i in qi]
    v, x, flip = v[gi], x[qi], flip[qi]
    truth, labels = np.array([cls.index(sn[i]) for i in qi]), np.array([cls.index(yn[i]) for i in gi])
    own = source_ids(photos, sketches)
    if not np.array_equal(labels[own.numpy()], truth):
        raise ValueError("Source identity mismatch")
    rows = get_panel(photos, sketches, truth, own, shard)
    drawing = torch.load(p / "drawing.pt", weights_only=True).cuda()
    photo = torch.load(p / "photo.pt", weights_only=True).cuda()
    model = torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt", map_location="cuda").eval()
    freeze_pairs(rows, x, flip, v, drawing, photo, float(model.logit_scale.exp()), truth, labels)
    sq = sorted({e["q"] for e in rows})
    gp = sorted({r[k] for r in rows for k in ("source","peer","unrelated","pos","neg") if k in r})
    print(f"{len(sq)} sketches and {len(gp)} photos selected", flush=True)
    qa, qloc = quadrant_scores(model, sketches, sq, drawing)
    pa, ploc = quadrant_scores(model, photos, gp, photo)
    del model
    raw_q, raw_p = (x[sq] @ drawing.T).double(), (v[gp] @ photo.T).double()
    qa, pa = qa.cuda().double(), pa.cuda().double()
    n = drawing.shape[0]
    rng = np.random.default_rng(42)
    folds = tuple(torch.as_tensor(f, device="cuda") for f in np.array_split(rng.permutation(n), 2))
    scramble = torch.as_tensor(np.stack([rng.permutation(4) for _ in range(n)]), device="cuda")
    pa_shuffled = pa.gather(2, scramble[None].expand(len(pa), -1, -1))
    for key in ("pos","neg","source","peer","unrelated"):
        chosen = [r for r in rows if key in r]
        for i in range(0, len(chosen), 40):
            batch = chosen[i:i+40]
            qids, gids = [qloc[r["q"]] for r in batch], [ploc[r[key]] for r in batch]
            for tag, observed in (("actual", pa), ("permuted", pa_shuffled)):
                val = predictability(qa[qids], observed[gids], raw_q[qids], raw_p[gids], folds)
                if not torch.isfinite(val).all():
                    raise ValueError("Non-finite held-word prediction")
                for row, score in zip(batch, val.tolist(), strict=True):
                    row[f"{key}_{tag}"] = score
    table = {"split": split, "shard": shard, "seed": 42, "code_sha256": sha(Path(__file__)),
             "fold_word_counts": [len(f) for f in folds], "classes": cls, "rows": rows}
    (p / f"regional-decisions-{split}-{shard}.json").write_text(json.dumps(table, separators=(",",":")))
    print(f"{sum('pos' in r for r in rows)}/{len(rows)} adjacent pairs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("sketchy_1","sketchy_2"))
    parser.add_argument("shard", type=int, choices=(0,1))
    args = parser.parse_args()
    main(args.split, args.shard)
