"""Separate aggregate DC and within-image allocation gaps directly from the original pixels."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.patch_input_domain import study
from tf_sbir import patch_energy_allocation as model
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches


data = study.data
CACHE = study.CACHE


def sources():
    return {**study.sources(), **study.capture.study.capture.common.sources(Path(__file__), Path(model.__file__))}


@torch.inference_mode()
def run(split, commit):
    data.setup()
    q, g, ql, gl, paths, cls, coverage = data.evaluate.load_split(CACHE, split)
    reader = study.capture.study.capture.capture.reader()
    src = study.capture.study.match(paths, ql, gl).cpu()
    mu = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    outputs = []
    rows = paths["sketch"] + paths["photo"]
    images = data.encode.Pixels(CACHE / "pixels", rows)
    for i, b in enumerate(threaded_batches(images, 128, 2, True)):
        pix = b.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float()/255
        outputs.append(model.measure(reader.visual, (pix-mu)/sd).cpu())
        if i % 96 == 0:
            print(split, i, flush=True)
    all_rows = torch.cat(outputs)
    _, measured = study.load(split, rows)
    err = float((measured[:, study.model.SENSORY.index("constant_share")]-all_rows[:, 0]).abs().max())
    assert err < 1e-4 and len(all_rows) == len(rows)
    n = len(ql)
    values = {"sketch": all_rows[:n], "source": all_rows[n:][src], "gallery": all_rows[n:]}
    groups = {"sketch": ql, "source": ql, "gallery": gl}
    arrays, summary = {}, {}
    for name, a in values.items():
        w = torch.nn.functional.one_hot(groups[name], len(cls)).T.double()
        arrays[name] = ((w@a)/w.sum(1, keepdim=True)).numpy()
        arrays[name+"_count"] = w.sum(1).numpy()
        summary[name] = dict(zip(model.NAMES, a.mean(0).tolist(), strict=True))
        print(name, np.round(a.mean(0).numpy(), 5), flush=True)
    f = data.OUT / f"allocation-{split}.npz"
    prior = data.OUT / f"input-{split}.json"
    assert data.evaluate.read(prior)["coverage"] == coverage
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(split=split, commit=commit, sources=sources(),
        device=torch.cuda.get_device_name(), branch="research/patch-input-domain", bank=data.evaluate.read(prior)["bank"],
        coverage=coverage, classes=cls, reference=data.encode.sha(prior), queries=n, photos=len(gl),
        seed=42, replay=err, results=summary, columns=model.NAMES, npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
