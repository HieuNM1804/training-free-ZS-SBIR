"""Local decision evidence under a geometry-preserving change of patch coordinates."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.static_patch_read import study
from experiments.last_query_specificity import study as earlier
from tf_sbir import word_switch_plane as model, sketched_word_switch as switch

data = study.data
BRANCH = "research/sketched-word-switch"
PLAN = ("Full native CLIP follow-up. Rotate all final patch contributions through pi "
        "in the complement of the two global image endpoints, preserving both readouts "
        "and all pairwise patch inner products. H1: on switched photos, residual word "
        "directions contribute a positive actual-minus-other-drawing margin outside "
        "the endpoint plane. H2: more than half of this source advantage is outside. "
        "H3: original spatial contrast beats both the plane and the reflected contrast "
        "in within-class source wins after per-map normalization. Require the same "
        "direction on both Sketchy splits. Measure pure chord and midpoint controls "
        "without words. No change to official score or transfer.")


def sources():
    return {**study.sources(), **earlier.sources(), **study.common.sources(
        Path(__file__), Path(model.__file__), Path(switch.__file__), Path(switch.evidence.__file__))}


@torch.inference_mode()
def run(split, commit):
    data.setup()
    q, g, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
    reader = study.common.capture.reader()
    words = data.word_banks()
    detail = torch.cat([switch.detail(p) for p in earlier.batches(paths["sketch"])])
    fields, errors, decisions, stats = [], [], [], []
    for i, pixels in enumerate(earlier.batches(paths["photo"])):
        u0, u, delta, _, residual = switch.evidence.decompose(reader, pixels)
        z, levels, idx, err = model.contrast(u0, u, delta, words["target"])
        fields.append(z)
        stats.append(levels)
        decisions.append(idx)
        sl = slice(i*64, i*64+len(pixels))
        check = (u-g["native"][sl]).abs().max()
        errors.append(torch.cat((err, torch.stack((residual.double(), check.double())))))
        if i%96==0:
            print("maps", i, errors[-1].tolist(), flush=True)
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    maps, choices, levels = torch.cat(fields), torch.cat(decisions), torch.cat(stats)
    peak = torch.stack(errors).max(0).values
    assert peak[:3].max()<1e-8 and peak[4]<1e-8 and peak.max()<1e-4, peak
    assert maps.shape==(len(gl), len(model.MAPS), 49)
    source = study.pilot.origin.previous.original.match(paths, ql, gl).cuda()
    assert (gl[source.cpu()]==ql).all()
    n, cols = len(ql), len(model.MAPS)
    output = torch.full((n, 2, cols), torch.nan, device="cuda", dtype=torch.double)
    counts = torch.zeros(n, device="cuda", dtype=torch.long)
    labels, gallery = ql.cuda(), gl.cuda()
    for i in range(0, len(gl), 64):
        sl = slice(i, i+64)
        # All drawings receive every score for every candidate before source matching.
        scores = (detail.double()@maps[sl].flatten(0, 1).T).reshape(n, -1, len(model.MAPS))
        assert torch.isfinite(scores).all()
        idx = torch.arange(i, i+scores.shape[1], device="cuda")
        own = source[:, None]==idx
        others = (labels[:, None]==gallery[sl])&~own
        rows, col = torch.where(own)
        totals = (scores*others[:, :, None]).sum(0, dtype=torch.float64)
        counts[rows] = others.sum(0)[col]
        output[rows, 0] = scores[rows, col].double()
        output[rows, 1] = totals[col]/counts[rows, None]
        if i%4096==0:
            print("scores", i, flush=True)
    assert (counts>0).all() and torch.isfinite(output).all()
    rankings = []
    for j, name in enumerate(model.MAPS):
        qmap, gmap = detail/7, model.unit(maps[:, j]).float()
        rank = []
        for i in range(0, n, 256):
            sl = slice(i, i+256)
            scores = qmap[sl]@gmap.T
            row = study.pilot.origin.rows(scores, source[sl], labels[sl], gallery)
            rank.append(row[:, [4, 5, 0, 1]].cpu())
        result = torch.cat(rank)
        print(name, int((result[:, 1]<11).sum()), flush=True)
        rankings.append(result)
    arrays = dict(ranks=torch.stack(rankings, 1).numpy(), sizes=torch.bincount(gl).numpy(), query_index=np.arange(n), class_id=ql.numpy(), source_id=source.cpu().numpy(),
                  donor_count=counts.cpu().numpy(), comparisons=output.cpu().numpy(),
                  levels=levels.cpu().numpy(), decision=choices.cpu().numpy())
    f = data.OUT/f"plane-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=n, photos=len(gl), coverage=coverage, anchors=0,
        device=torch.cuda.get_device_name(), seed=42, branch=BRANCH, commit=commit, sources=sources(),
        plan=PLAN, errors=peak.tolist(), maps=model.MAPS, fields=model.FIELDS, ranks=model.RANKS,
        npz_sha256=data.encode.sha(f)))
    print("complete", split, int((levels[:, 0]<0).sum()), int(counts.sum()), flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
