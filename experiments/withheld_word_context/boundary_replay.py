"""Is the deletion sign attached to a word, a class, or a specific query? Label audit only."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.conditional_photo_offset import study as prev
from tf_sbir import withheld_word_context as model, reflected_retrieval

original, data, ar = prev.original, prev.data, prev.ar
local_agreement_retrieval = prev.local_agreement_retrieval
BRANCH = "research/withheld-word-context"
PLAN = ("Inspect all pivotal deletions including the non-unique cases. Test whether the word's "
        "own photo probabilities can identify a needed word from its gallery profile within "
        "the correct class, independently of the sketch. Match the geometric readout and "
        "the original plus deletion ranks. Check whether the effect persists after replacing "
        "all gallery competition except the word's own by its neutral counterpart. "
        "Entirely post-score diagnostics. No labels or cross-query moments for inference.")
COLUMNS = ("native", "without", "word_only", "word_geometry", "geometry", "native_margin",
           "without_margin", "word_margin", "word_geometry_margin", "geometry_margin",
           "log_mean_ratio", "word_ap", "word_precision", "word_geometry_ap", "word_geometry_precision",
           "word_source_log_ratio", "withheld", "log_compatibility", "log_background",
           "class_log_context_lift", "odds")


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
        at, words = np.nonzero(flips)
        selected, inverse = np.unique(at, return_inverse=True)
        single = flips.sum(1)[at]==1
        k = audit["k"]
    def encode(files, role):
        accum = {}
        for n, batch in enumerate(ar.earlier.batches(files)):
            for name, item in encoder.encode(batch, role).items():
                accum.setdefault(name, []).append(item)
            if n%96 == 0:
                print(role, n, flush=True)
        return {key: torch.cat(rows) for key, rows in accum.items()}
    bank = encode(refs, "photo")["lexical"]
    tables = model.statistics(bank)
    queries = encode([paths["sketch"][i] for i in selected], "sketch")
    photos = encode(paths["photo"], "photo")
    y = photos["lexical"].double()
    all_lift = model.corroboration(queries["lexical"], tables).log()
    hist = []
    for i in range(0, len(at), 64):
        sl = slice(i, i+64)
        qi = torch.as_tensor(inverse[sl], device=y.device)
        query = {key: x[qi] for key, x in queries.items()}
        p = query["lexical"].double()
        t = query["point"] @ photos["point"].T
        v = query["visual"] @ photos["visual"].T
        kl = reflected_retrieval.gaussian.divergence(query["inverse"], query["logdet"],
                                                    photos["covariance"], photos["logdet"])
        geom = (((t+v)/2)*(-kl).exp()).double()
        w = torch.as_tensor(words[sl], device=y.device)
        j = torch.arange(len(qi), device=y.device)
        mass = p[j, w]
        without = p.clone()
        without[j, w] = 0.
        single_word = y[:, w].T
        term = single_word*geom
        native = geom*(p @ y.T)
        deletion = geom*(without @ y.T)
        # Query and gallery labels below this point for evaluation only.
        labels = ql[at[sl]]
        correct = labels.cuda()[:, None] == gl.cuda()[None, :]
        false_above, margins = [], []
        for value in (native, deletion, single_word, term, geom):
            top = value.masked_fill(~correct, -torch.inf).max(1).values
            kth = value.masked_fill(correct, -torch.inf).topk(k, dim=1).values[:, -1]
            false_above.append(((value > top[:, None]) & ~correct).sum(1).double())
            assert (top>0).all() and (kth>0).all()
            margins.append((top/kth).log())
        def log_ratio(value):
            return ((value*correct).sum(1)/correct.sum(1)).log()-((value*~correct).sum(1)/(~correct).sum(1)).log()
        truth = single_word[j, source[at[sl]].cuda()]
        bg = (single_word*~correct).sum(1)/(~correct).sum(1)
        # Conditional word support within a gallery class is an oracle diagnostic.
        # All rows enter either the true class average or the other-class average.
        residual = without/without.sum(1, keepdim=True)
        positive = (residual*tables[0][w]).sum(1)/tables[2][w]
        background = (residual*tables[1][w]).sum(1)
        # Keep the original double precision for the strict deletion event, which is a
        # raw inequality. Official metrics always use float32 inputs, including controls.
        ap1 = data.metric(single_word.float().contiguous(), labels, gl, split, canonical=True).to(y)
        ap2 = data.metric(term.float().contiguous(), labels, gl, split, canonical=True).to(y)
        x = torch.stack((*false_above, *margins, log_ratio(single_word), *ap1.T, *ap2.T,
                         (truth/bg).log(), all_lift[qi, w], positive.log(), background.log(),
                         log_ratio(residual @ y.T), (mass/without.sum(1)).log()), dim=1)
        assert torch.isfinite(x).all() and x.shape[1]==len(COLUMNS)
        hist.append(x.cpu().numpy())
    z = np.concatenate(hist)
    out = data.OUT/f"replay-{split}.npz"
    np.savez_compressed(out, query_index=at, word=words, needed=hit[at], single=single,
                        class_id=ql[at].numpy(), source_id=source[at].cpu().numpy(), measurements=z)
    data.encode.write_json(out.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, panel=len(at), deletions=data.encode.sha(file),
        names=COLUMNS, k=k, npz_sha256=data.encode.sha(out)))
    print("events, replay mismatches", len(at), ((z[:, 0]<k)!=hit[at]).sum(), ((z[:, 1]<k)==hit[at]).sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
