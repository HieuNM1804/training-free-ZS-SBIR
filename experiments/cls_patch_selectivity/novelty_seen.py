"""Post-lock controls on the archived 32 seen classes. All descriptors use a single image."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from encode import CHECKPOINT_SHA256, parameter_hash
from evaluate import paired_interval
from full_replay import PixelFiles
from stage import digest, write_json
from tf_sbir.cls_patch_selectivity import FinalPatchReadout, reject_reference
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches
from tf_sbir.metrics import evaluate_batch


SEEN_SHA256 = "e15de7567f30821aa5fccc257976fa6cb82048d790085da08e898902b89cc2b4"


def rows_for(out):
    rows = json.loads((out / "rows.json").read_text())
    assert len(rows) == 6144 and digest("\n".join(rows).encode()) == SEEN_SHA256
    return rows


@torch.inference_mode()
def controls(reader, pixels):
    v = reader.visual
    patches = v.conv1(pixels).flatten(2).transpose(1, 2)
    cls = v.class_embedding.to(patches.dtype).expand(len(pixels), 1, -1)
    z = torch.cat((cls, patches), 1) + v.positional_embedding.to(patches.dtype)
    z = v.ln_pre(z).transpose(0, 1)
    for block in reader.blocks[:-1]:
        z = block(z)
    last = reader.blocks[-1]
    x = last.ln_1(z).transpose(0, 1)
    attn = last.attn
    q, k, val = F.linear(x, attn.in_proj_weight, attn.in_proj_bias).chunk(3, dim=-1)

    def heads(y):
        return y.reshape(len(pixels), -1, 12, 64).transpose(1, 2).float()

    weights = (heads(q[:, :1]) @ heads(k).transpose(-1, -2) / 8).softmax(-1)
    u = reader._read_cls(z[0], (weights @ heads(val)).squeeze(2))
    self_message = weights[:, :, 0, :1] * heads(val)[:, :, 0]
    r = reader._read_cls(z[0], self_message)
    no_attention = reader._read_cls(z[0], torch.zeros_like(self_message))
    previous_cls = F.normalize((v.ln_post(z[0]) @ v.proj).float(), dim=-1)

    # Sum the final-layer patch contributions in equations 1–2 of TraceCLIP
    # to form one image vector. Use its linear W_OV and W_proj readout;
    # this is an SBIR control, not the paper's dense vision-language pipeline.
    wv = attn.in_proj_weight.chunk(3, dim=0)[2]
    values_linear = F.linear(x[:, 1:], wv)
    pooled = (weights[..., 1:] @ heads(values_linear)).squeeze(2).reshape(len(pixels), 768)
    direct = F.linear(pooled, attn.out_proj.weight.float()) @ v.proj.float()
    diff = u - r
    if (diff.norm(dim=-1) < torch.finfo(torch.float16).eps).any():
        raise ValueError("Degenerate difference between unit outputs on the seen set.")
    return {
        "native": u, "reference_alone": r, "locked": reject_reference(u, r),
        "unit_difference": F.normalize(diff, dim=-1),
        "reject_zero_attention": reject_reference(u, no_attention),
        "reject_previous_cls": reject_reference(u, previous_cls),
        "pooled_patch_contributions": F.normalize(direct, dim=-1),
    }


@torch.inference_mode()
def encode(out, ck, worker):
    with ck.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == CHECKPOINT_SHA256
    v = torch.jit.load(str(ck), map_location="cpu").visual.eval().cuda()
    reader = FinalPatchReadout(v)
    before = parameter_hash(v)
    rows = rows_for(out)[worker::2]
    mean = torch.tensor(CLIP_MEAN, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device="cuda").view(1, 3, 1, 1)
    buffers = {}
    min_replay = 1.0
    for n, raw in enumerate(threaded_batches(PixelFiles(out / "pixels", rows), 128, 2, True)):
        rgb = raw.cuda(non_blocking=True).permute(0, 3, 1, 2).float() / 255
        pixels = ((rgb - mean) / std).to(v.conv1.weight.dtype)
        features = controls(reader, pixels)
        if n == 0:
            actual = F.normalize(v(pixels).float(), dim=-1)
            min_replay = (features["native"] * actual).sum(-1).min().item()
            assert min_replay > 0.9999
        for k, tensor in features.items():
            buffers.setdefault(k, []).append(tensor.cpu())
    assert parameter_hash(v) == before
    temp = out / f"worker-{worker}.tmp"
    torch.save({"features": {k: torch.cat(parts) for k, parts in buffers.items()},
                "min_native_replay": min_replay, "rows_hash": digest("\n".join(rows).encode()),
                "device": torch.cuda.get_device_name(), "visual_parameters_sha256": before}, temp)
    temp.replace(out / f"worker-{worker}.pt")


@torch.inference_mode()
def score(out):
    rows = rows_for(out)
    packs = [torch.load(out / f"worker-{i}.pt", weights_only=True) for i in range(2)]
    for i, pack in enumerate(packs):
        assert pack["rows_hash"] == digest("\n".join(rows[i::2]).encode())
    categories = [p.split("/")[2] for p in rows]
    ids = {name: i for i, name in enumerate(dict.fromkeys(categories))}
    labels = torch.tensor([ids[c] for c in categories])
    nq = sum(p.startswith("sketchy/sketch/") for p in rows)
    assert nq == 2048 and len(ids) == 32
    tables = {}
    for k in packs[0]["features"]:
        x = torch.stack([p["features"][k] for p in packs], dim=1).flatten(0, 1).cuda()
        assert torch.isfinite(x).all() and (x.norm(dim=1) - 1).abs().max() < 1e-5
        g = x[nq:].T.contiguous()
        values = []
        for lo in range(0, nq, 128):
            hi = min(nq, lo + 128)
            sims = (x[lo:hi] @ g).cpu()
            values.append(evaluate_batch(list(zip(sims, labels[lo:hi], strict=True)), labels[nq:], 0, 100))
        tables[k] = torch.cat(values)
    summary = {}
    for name, t in tables.items():
        delta = tables["locked"][:, 0] - t[:, 0]
        summary[name] = {"mAP_pct": 100 * t[:, 0].mean().item(), "P100_pct": 100 * t[:, 1].mean().item(),
                         "locked_minus_arm_pp": 100 * delta.mean().item(),
                         "class_paired_95_pp": paired_interval(delta, labels[:nq])}
    assert abs(summary["locked"]["mAP_pct"] - 47.3573923) < 0.05
    assert abs(summary["native"]["mAP_pct"] - 24.4920292) < 0.05
    np.savez_compressed(out / "novelty-queries.npz", class_id=labels[:nq].numpy(),
                        **{k: v.numpy() for k, v in tables.items()})
    prior_features = Path(__file__).resolve().parents[2] / "tf_sbir" / "cls_patch_selectivity.py"
    write_json(out / "novelty-summary.json", {
        "protocol": "post-lock mechanistic controls, 32 Sketchy seen classes only",
        "base_commit": "7520dc9", "seed": 42, "queries": nq, "gallery": len(rows)-nq,
        "rows_sha256": SEEN_SHA256, "script_sha256": digest(Path(__file__).read_bytes()),
        "checkpoint_sha256": CHECKPOINT_SHA256, "original_method_sha256": digest(prior_features.read_bytes()),
        "torch": str(torch.__version__), "devices": [p["device"] for p in packs],
        "min_native_replay": min(p["min_native_replay"] for p in packs),
        "metrics": summary, "npz_sha256": digest((out / "novelty-queries.npz").read_bytes()),
    })
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--worker", type=int, choices=(0, 1))
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.worker is None:
        score(args.out)
    else:
        encode(args.out, args.checkpoint, args.worker)
