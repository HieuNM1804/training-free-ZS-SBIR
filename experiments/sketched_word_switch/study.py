"""Can strokes localize which last-block messages change the winning photo word?"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.static_patch_read import study
from experiments.last_query_specificity import study as earlier
from tf_sbir import sketched_word_switch as model

data = study.data
BRANCH = "research/sketched-word-switch"
PLAN = ("Full Sketchy analysis of the native last photo write. Fix each photo's final "
        "winner versus the strongest alternative before the write. Primary panel is "
        "changed winners. H1: the extra change aligned with the actual drawing's local "
        "contrast relative to drawings of other sources in the same class is positive "
        "even after allocating total change by magnitude. Require the same sign with "
        "single-message deletions. H2: more than half the raw localization advantage "
        "remains after removing the magnitude term. H3: drawings of the same photo "
        "that put relatively more contrast on decision-specific positions favor the "
        "new word more often in their own native drawing read, tested on all unordered "
        "redraw pairs. Use both directions of the text prompt only as diagnostics. "
        "No change to retrieval, no layer or parameter selection and no TU.")


def sources():
    return {**study.sources(), **earlier.sources(), **study.common.sources(
        Path(__file__), Path(model.__file__), Path(model.evidence.__file__))}


@torch.inference_mode()
def run(split, commit):
    data.setup()
    q, g, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
    reader = study.common.capture.reader()
    words = data.word_banks()
    draw, photo = (100*(q["native"]@words[k].T) for k in ("source", "target"))
    detail = torch.cat([model.detail(p) for p in earlier.batches(paths["sketch"])])
    fields, errors, decisions, stats = [], [], [], []
    for i, pixels in enumerate(earlier.batches(paths["photo"])):
        z, levels, idx, err, u = model.read(reader, pixels, words["target"])
        fields.append(z)
        stats.append(levels)
        decisions.append(idx)
        sl = slice(i*64, i*64+len(pixels))
        check = (u-g["native"][sl]).abs().max()
        errors.append(torch.cat((err, check[None])))
        if i%96==0:
            print("maps", i, errors[-1].tolist(), flush=True)
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    maps, choices, levels = torch.cat(fields), torch.cat(decisions), torch.cat(stats)
    peak = torch.stack(errors).max(0).values
    assert peak[:4].max()<.001 and peak[4:].max()<1e-4, peak
    assert maps.shape==(len(gl), len(model.MAPS), 49)
    source = study.pilot.origin.previous.original.match(paths, ql, gl).cuda()
    assert (gl[source.cpu()]==ql).all()
    n, cols = len(ql), len(model.MAPS)+len(model.VOTES)
    output = torch.full((n, 2, cols), torch.nan, device="cuda", dtype=torch.double)
    counts = torch.zeros(n, device="cuda", dtype=torch.long)
    labels, gallery = ql.cuda(), gl.cuda()
    for i in range(0, len(gl), 64):
        sl = slice(i, i+64)
        # All drawings receive every score for every candidate before source matching.
        scores = (detail@maps[sl].flatten(0, 1).T).reshape(n, -1, len(model.MAPS))
        scores = torch.cat((scores, torch.stack(model.votes(draw, photo, choices[sl]), -1)), -1)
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
    arrays = dict(query_index=np.arange(n), class_id=ql.numpy(), source_id=source.cpu().numpy(),
                  donor_count=counts.cpu().numpy(), comparisons=output.cpu().numpy(),
                  levels=levels.cpu().numpy(), decision=choices.cpu().numpy())
    f = data.OUT/f"switch-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=n, photos=len(gl), coverage=coverage, anchors=0,
        device=torch.cuda.get_device_name(), seed=42, branch=BRANCH, commit=commit, sources=sources(),
        plan=PLAN, errors=peak.tolist(), maps=model.MAPS, fields=model.FIELDS, votes=model.VOTES,
        npz_sha256=data.encode.sha(f)))
    print("complete", split, int(levels[:, 7].sum()), int(counts.sum()), flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
