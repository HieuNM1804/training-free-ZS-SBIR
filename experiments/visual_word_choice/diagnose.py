"""Can an independently drawn visual comparison adjudicate between two sketch noun proposals?"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_photo_offset import study as prev
from tf_sbir import visual_word_choice as model
from tf_sbir.single_noun import geometry
from tf_sbir import static_patch_read

original, data, ar = prev.original, prev.data, prev.ar
local_agreement_retrieval = prev.local_agreement_retrieval
BRANCH = "research/visual-word-choice"
PLAN = ("Diagnostic only. Among all single pivotal events, compare the correct and misleading "
        "cases at matched word identity and odds in both directions. Expect direct visual "
        "support to distinguish roles more than text support and current query support. "
        "Compare anchor breaks, pairwise visual minus text wins and the change in the visual "
        "score alone after replacing the query. Also assess events with multiple pivotal "
        "words, and distinguish presence of a pivotal word from correctness of its sign.")
NAMES = ("fixed", "current", "text", "visual_delta", "visual_text_delta", "fixed_minus_current",
         "first", "second", "shuffled", "unconditional")


def sources():
    return {**prev.sources(), **original.common.sources(Path(__file__), Path(model.__file__), Path(static_patch_read.__file__))}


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
    filters = original.model.filters(encoder.reader)
    anchors = prev.extract(encoder, filters, refs, "photo")
    mu, white, _ = geometry(anchors["visual"].cpu())
    reference = F.normalize((anchors["visual"]-mu) @ white, dim=-1)
    y = anchors["lexical"]
    cond = model.reference(y)
    parity = [model.reference(y[j::2]) for j in (0, 1)]
    order = torch.randperm(len(refs), generator=torch.Generator().manual_seed(42)).cuda()
    file = Path("/kaggle/working/single-word-fragility/results")/f"deletions-{split}.npz"
    audit = data.evaluate.read(file.with_suffix(".json"))
    assert data.encode.sha(file) == audit["npz_sha256"]
    with np.load(file) as old:
        hit = old["local_counts"][:, 0] < audit["k"]
        flips = np.unpackbits(old["local_bits"], axis=1, count=601).astype(bool) != hit[:, None]
        row, word = np.nonzero(flips)
        ids = np.unique(row)
        one = flips.sum(1)[row] == 1
    answers, probs, errors = [], [], []
    paths_q = [paths["sketch"][i] for i in ids]
    for i, pixels in enumerate(ar.earlier.batches(paths_q)):
        reads = []
        def hook(layer, inputs, output):
            reads.append(static_patch_read.comparisons(encoder.reader, output, filters))
        handle = encoder.reader.blocks[-2].register_forward_hook(hook)
        try:
            item = encoder.encode(pixels, "sketch")
        finally:
            handle.remove()
        (v, error), = reads
        errors.append(error)
        feat = F.normalize((v-mu) @ white, dim=-1)
        fixed, current = feat[-1] @ reference.T, feat[1] @ reference.T
        text = item["point"] @ anchors["point"].T
        p = item["lexical"]
        scores = [fixed, current, text, fixed-current, fixed-text]
        # Conditional probability of winning, with a random proposal for the rival.
        values = [model.choice(p, cond, x)[1] for x in scores]
        values.append(values[0]-values[1])
        values.extend(model.choice(p, parity[j], fixed[:, j::2])[1] for j in (0, 1))
        values.append(model.choice(p, cond, fixed[:, order])[1])
        values.append(model.choice(p, cond, fixed, uniform=True)[1])
        answers.append(torch.stack(values, 2).cpu().numpy())
        probs.append(p.cpu().numpy())
    assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
    ix = np.searchsorted(ids, row)
    table, prob = np.concatenate(answers), np.concatenate(probs)
    np.testing.assert_array_equal(ids[ix], row)
    assert table.shape == (len(ids), 601, len(NAMES)) and np.isfinite(table).all()
    top = prob.argmax(1)
    records = table[ix, word]
    out = data.OUT/f"diagnose-{split}.npz"
    np.savez_compressed(out, query_index=row, word=word, needed=hit[row], single=one,
                        lexical=prob[ix, word], comparisons=records, top=top[ix],
                        best=table[ix, top[ix]], class_id=ql[row].numpy())
    data.encode.write_json(out.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, names=NAMES,
        deletions=data.encode.sha(file), error=torch.stack(errors).max().item(), npz_sha256=data.encode.sha(out)))
    print("verified", len(ids), len(row), records.mean(0))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
