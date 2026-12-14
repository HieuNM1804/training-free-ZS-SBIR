"""Freeze descriptors for a random baseline of structural similarities per query."""

import argparse
from pathlib import Path

import torch

from experiments.fixed_photo_reference import bank
from experiments.patch_relation_geometry import capture, cross, study
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches


data = study.data
CACHE = study.CACHE
BANK = data.ROOT/"spatial_reference.pt"
ROLES = ("joint", "null", "cka")


def sources():
    return {**cross.sources(), **study.original.capture.common.sources(Path(__file__), Path(bank.__file__))}


@torch.inference_mode()
def run(commit):
    data.setup()
    original, digest = study.original.capture.capture.reference()
    manifest = data.evaluate.read(CACHE/"seen/rows.json")
    rows = [p for p in manifest if p.split("/")[1] == "photo"]
    assert data.encode.rows_digest(manifest) == bank.SEEN
    assert len(rows) == 4096 and [bank.row_id(p) for p in rows] == original["ids"]
    reader = study.original.capture.capture.reader()
    relations = capture.method.PatchRelations(device="cuda")
    mu = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    pixels = data.encode.Pixels(CACHE/"pixels", rows)
    feats = {k: [] for k in ROLES}
    for batch in threaded_batches(pixels, 96, 2, True):
        x = batch.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float()/255
        vals = relations.descriptors(capture.tokens(reader, (x-mu)/sd))
        for key in feats:
            feats[key].append(vals[key].cpu())
    values = {k: torch.cat(rows) for k, rows in feats.items()}
    assert all(len(t) == 4096 and (t.norm(2, 1)-1).abs().max() < 1e-5 for t in values.values())
    torch.save({"features": values, "bank": digest, "sources": sources()}, BANK)
    info = dict(commit=commit, branch="research/structural-rank-evidence", device=torch.cuda.get_device_name(),
                bank=digest, sources=sources(), rows=len(rows), used_labels=False, used_seen_sketches=False,
                sha256=data.encode.sha(BANK), manifest=data.encode.rows_digest(rows))
    data.encode.write_json(data.OUT/"reference.json", info)
    print(info["sha256"], len(rows), flush=True)


def load():
    reference = data.evaluate.read(data.OUT/"reference.json")
    assert reference["sources"] == sources() and data.encode.sha(BANK) == reference["sha256"]
    pack = torch.load(BANK, weights_only=True, mmap=True)
    assert pack["bank"] == reference["bank"] and pack["sources"] == sources()
    return {k: v.cuda() for k, v in pack["features"].items()}, reference


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("commit")
    run(p.parse_args().commit)
