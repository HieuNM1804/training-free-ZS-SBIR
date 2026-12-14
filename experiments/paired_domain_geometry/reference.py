"""Fixed 4096 unlabeled photo references for mean interventions in the CLS residual stream."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.paired_domain_geometry import study
from experiments.fixed_photo_reference import bank
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches


data = study.data
CACHE = study.CACHE


def sources():
    return {**study.sources(), **study.capture.common.sources(Path(__file__), Path(bank.__file__))}


def codes(trajectory, v):
    ln = v.ln_post
    x = study.model.residual_readout(trajectory, ln.weight, ln.bias, v.proj, ln.eps)
    actual = F.normalize(ln(trajectory[:, -1]) @ v.proj)
    assert (x.sum(1)-actual).abs().max() < 1e-5
    return x


@torch.inference_mode()
def run(commit):
    data.setup()
    mem, digest = study.capture.capture.reference()
    rows = data.evaluate.read(CACHE / "seen/rows.json")
    paths = [p for p in rows if p.split("/")[1] == "photo"]
    assert data.encode.rows_digest(rows) == bank.SEEN
    assert len(paths) == 4096 and [bank.row_id(p) for p in paths] == mem["ids"]
    reader = study.capture.capture.reader()
    mean = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    std = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    images = data.encode.Pixels(CACHE / "pixels", paths)
    words = data.word_banks()["target"]
    axes = tuple(study.capture.capture.moment.axes(mem[k], 16) for k in ("native", "patch"))
    parts, original = [], []
    worst = pos = 0
    for raw in threaded_batches(images, 48, 2, True):
        x = raw.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float() / 255
        sl = slice(pos, pos+len(x))
        pos += len(x)
        u, v = (mem[k][sl].cuda() for k in ("native", "patch"))
        _, trace, err = study.capture.forward(reader, (x-mean)/std, u, v, words, axes)
        worst = max(worst, err)
        parts.append(codes(trace["states"], reader.visual).cpu())
        original.append(trace["states"].cpu())
    assert pos == len(paths)
    states = torch.cat(original)
    x = torch.cat(parts)
    out = data.ROOT / "reference-states.pt"
    torch.save(dict(states=states, parts=x, bank=digest), out)
    avg = x.double().mean(0)
    agreement = F.cosine_similarity(x[::2].double().mean(0), x[1::2].double().mean(0))
    meta = dict(commit=commit, branch="research/paired-domain-geometry", device=torch.cuda.get_device_name(),
        bank=digest, rows=pos, maximum=worst, sources=sources(), file_sha256=data.encode.sha(out),
        mean_norm=avg.norm(dim=1).tolist(), agreement=agreement.tolist())
    data.encode.write_json(data.OUT / "reference.json", meta)
    print(pos, worst, float(agreement.min()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("commit")
    run(p.parse_args().commit)
