"""Can the 600 other nouns tell whether the same noun was helpful at the same odds?"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.conditional_photo_offset import study as prev
from tf_sbir import withheld_word_context as model

original, data, ar = prev.original, prev.data, prev.ar
local_agreement_retrieval = prev.local_agreement_retrieval
BRANCH = "research/withheld-word-context"
PLAN = ("Retrospective test on queries with exactly one pivotal word under the archived local "
        "retrieval. Compare needed minus harmful at matched word and odds in each interpolation "
        "direction. Primary: log lift from collisions between other words only, conditional on "
        "excluding the candidate from the frozen seen photo's second draw. Expect positive in "
        "both splits and both directions and above the wrong-word and inclusive controls. "
        "No ranking development before the test. Inspect bank halves and effective sample sizes.")


def sources():
    return {**prev.sources(), **original.common.sources(Path(__file__), Path(model.__file__))}


@torch.inference_mode()
def run(split, commit):
    data.setup()
    _, _, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
    raw, digest = original.common.capture.reference()
    bank = original.pilot.reference.bank
    rows = data.evaluate.read(original.pilot.reference.CACHE / "seen/rows.json")
    assert data.encode.rows_digest(rows) == bank.SEEN
    refs = [r for r in rows if r.split("/")[1] == "photo"]
    assert len(refs) == 4096 and [bank.row_id(p) for p in refs] == raw["ids"]
    checkpoint = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    encoder = local_agreement_retrieval.LocalAgreementRetrieval(checkpoint, data.base.REF/"anchors.pt")
    source = original.pilot.origin.previous.original.match(paths, ql, gl)
    file = Path("/kaggle/working/single-word-fragility/results")/f"deletions-{split}.npz"
    audit = data.evaluate.read(file.with_suffix(".json"))
    assert data.encode.sha(file) == audit["npz_sha256"]
    with np.load(file) as old:
        np.testing.assert_array_equal(old["query_index"], np.arange(len(ql)))
        np.testing.assert_array_equal(old["class_id"], ql.numpy())
        np.testing.assert_array_equal(old["source_id"], source.cpu().numpy())
        hit = old["local_counts"][:, 0] < audit["k"]
        flips = np.unpackbits(old["local_bits"], axis=1, count=601).astype(bool) != hit[:, None]
        rows = np.flatnonzero(flips.sum(1)==1)
        word = flips[rows].argmax(1)
    def nouns(files, role):
        return torch.cat([encoder.encode(batch, role)["lexical"] for batch in ar.earlier.batches(files)])
    photo = nouns(refs, "photo")
    tables = [model.statistics(p) for p in (photo, photo[::2], photo[1::2])]
    print("seen rows", len(photo), flush=True)
    sketch = nouns([paths["sketch"][i] for i in rows], "sketch")
    # Only now read out the previously pivotal columns from all 601 independently computed lifts.
    stats = model.diagnostics(sketch, *tables)
    assert torch.isfinite(stats).all() and stats.shape == (len(rows), 601, len(model.NAMES))
    tokens = torch.as_tensor(word, device=sketch.device)
    idx = torch.arange(len(rows), device=sketch.device)
    p = sketch.double()
    p = p/p.sum(1, keepdim=True)
    odds = torch.logit(p[idx, tokens])
    first = model.direct(sketch[:16], photo, tokens[:16]).log()
    check = (first-stats[idx[:16], tokens[:16], 0]).abs().max()
    assert check < 1e-8 and torch.isfinite(odds).all()
    assert not any(t.requires_grad or t.grad is not None for t in encoder.reader.visual.parameters())
    out = data.OUT/f"context-{split}.npz"
    np.savez_compressed(out, query_index=rows, word=word, needed=hit[rows], log_odds=odds.cpu().numpy(),
                        class_id=ql[rows].numpy(), source_id=source[rows].cpu().numpy(),
                        diagnostics=stats[idx, tokens].cpu().numpy())
    data.encode.write_json(out.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, panel=len(rows), deletions=data.encode.sha(file),
        names=model.NAMES, error=check.item(), npz_sha256=data.encode.sha(out)))
    print("done", len(rows), check.item(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
