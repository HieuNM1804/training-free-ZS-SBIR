"""Study 601-way single-deletion experiments after scoring. Labels never enter retrieval."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.paired_domain_geometry import reference, study
from experiments.patch_relation_geometry import cross
from tf_sbir import word_role_trajectory as model

data = cross.data
BRANCH = "research/word-role-trajectory"
INPUT = data.ROOT.parent / "single-word-fragility/results"


def sources():
    return {**cross.sources(), **reference.sources(), **cross.common.sources(Path(__file__), Path(model.__file__))}


def events(pack, k, name):
    hit = np.unpackbits(pack[name+"_bits"], axis=1, count=601).astype(bool)
    pre = pack[name+"_counts"][:, 0] < k
    flip = hit != pre[:, None]
    selected = np.flatnonzero(flip.sum(1) == 1)
    return selected, flip[selected].argmax(1), pre[selected]


@torch.inference_mode()
def run(split, commit):
    data.setup()
    q, g, cov, src, ql, gl, paths, classes, coverage, idx, meta, err, replay = cross.inputs(split)
    f = INPUT / f"deletions-{split}.npz"
    info = data.evaluate.read(f.with_suffix(".json"))
    assert data.encode.sha(f) == info["npz_sha256"] and info["bank"] == meta["bank_sha256"]
    words = data.word_banks()
    raw = (100 * (q["u"] @ words["source"].T)).softmax(1)
    reader = cross.common.capture.reader()
    memory = cross.NounMatch(data.ROOT / "baselines/text601_k8_sum", cross.common.capture.reference()[0])
    z = study.load(split, paths["sketch"])["states"]
    trace = reference.codes(z, reader.visual)
    trace_error = float((trace.sum(1) - q["u"]).abs().max())
    assert trace_error < 1e-4
    batch = data.evaluate.load_split(reference.CACHE, split)[0]
    b1 = memory.prior(q["u"], 601, 30)
    results, arrays = {}, {}
    print("replayed", trace_error, flush=True)
    with np.load(f) as pack:
        np.testing.assert_array_equal(pack["query_index"], idx)
        np.testing.assert_array_equal(pack["source_id"], src.cpu().numpy())
        for name, p in (("plain", raw), ("local", q["lex"])):
            rows, keys, needed = events(pack, info["k"], name)
            word = torch.as_tensor(keys, device="cuda")
            table, own, gap, error = model.evidence(p[rows], word, trace[rows], g["u"][src[rows]],
                batch["patch"][rows], b1[rows], words["source"], words["target"])
            assert error < 1e-8
            assert torch.isfinite(own).all() and torch.isfinite(gap).all()
            x = torch.stack(list(table.values()), 1)
            assert torch.isfinite(x).all()
            for key, value in dict(query_index=rows, class_id=ql[rows].numpy(), source_id=pack["source_id"][rows],
                                   needed=needed, word=keys, evidence=x.cpu().numpy(), centered=own.cpu().numpy(),
                                   contrast=gap.cpu().numpy()).items():
                arrays[name+"_"+key] = value
            results[name] = dict(necessary=int(needed.sum()), harmful=int((~needed).sum()),
                                 error=float(error), columns=list(table))
            print(name, results[name], flush=True)
    out = data.OUT / f"trajectory-{split}.npz"
    np.savez_compressed(out, **arrays)
    tags = ["initial"] + [x+str(i) for i in range(1, 13) for x in ("attn", "mlp")] + ["bias"]
    data.encode.write_json(out.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage, diagnostic=True,
        seed=42, branch=BRANCH, commit=commit, device=torch.cuda.get_device_name(), b1_error=err,
        bank=info["bank"], replay=replay, trace_error=trace_error, sources=sources(), results=results,
        parts=tags, deletion_file=info["npz_sha256"], npz_sha256=data.encode.sha(out),
        contrast="Compare opposite roles at fixed word and interpolated sketch log odds, separately by direction. "
                 "Test marginal word support against the strength of the alternatives and the residual path."))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
