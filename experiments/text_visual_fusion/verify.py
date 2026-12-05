"""Replay the selected retrieval API from pixels and validate exported result tables."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
import torch

from experiments.text_visual_fusion import encode, evaluate, protocol
from tf_sbir import text_patch_retrieval
from tf_sbir.text_visual_fusion import fused_gallery, fused_query


def images(root, names, ids):
    result = []
    for i in ids:
        with Image.open(root / names[int(i)]) as im:
            result.append(im.convert("RGB"))
    return result


@torch.inference_mode()
def replay(out, checkpoint):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dest = out / "evaluation"
    assert evaluate.read(dest / "lock.json")["primary"] == "patch--fixed25"
    api = text_patch_retrieval.TextPatchRetrieval(checkpoint, evaluate.ATOM_BANK)
    checks = {}
    for split in ("seen",) + protocol.SPLITS:
        q, g, _, _, rows, _, _ = evaluate.load_split(out, split)
        iq = np.linspace(0, len(rows["sketch"])-1, 17, dtype=int)
        ig = np.linspace(0, len(rows["photo"])-1, 23, dtype=int)
        sketches = images(out/"pixels", rows["sketch"], iq)
        photos = images(out/"pixels", rows["photo"], ig)
        x, y = api.encode_sketches(sketches), api.encode_photos(photos)
        first = api.encode_sketches(sketches[:1])
        x0 = fused_query(api.text.describe(q["native"][iq])[0], q["patch"][iq], .25)
        y0 = fused_gallery(g["native"][ig], g["patch"][ig])
        cos_err = ((x @ y.T) - (x0 @ y0.T)).abs().max().item()
        single_err = (x[:1]-first).abs().max().item()
        vec_err = max((x-x0).abs().max().item(), (y-y0).abs().max().item())
        assert max(cos_err, single_err, vec_err) < 3e-5
        checks[split] = {"sketches":len(x), "photos":len(y), "max_vector_error":vec_err,
                         "max_cosine_error":cos_err, "max_singleton_error":single_err}
    encode.write_json(dest / "api-replay.json", {"checks":checks, "deployment_sha256":encode.sha(text_patch_retrieval.__file__),
                      "verify_sha256":encode.sha(__file__), "device":torch.cuda.get_device_name(),
                      "lock_sha256":encode.sha(dest/"lock.json")})


def validate_tables(out):
    dest = out / "evaluation"
    lock = evaluate.read(dest / "lock.json")
    assert lock["sources"] == evaluate.implementation()
    assert evaluate.read(dest / "api-replay.json")["lock_sha256"] == encode.sha(dest/"lock.json")
    result = {}
    for split in ("seen",) + protocol.SPLITS:
        s = evaluate.read(dest / f"{split}.json")
        npz = dest / f"{split}-queries.npz"
        assert encode.sha(npz) == s["query_records_sha256"]
        if split != "seen":
            d = evaluate.read(dest / f"{split}-matches.json")
            assert d["lock_sha256"] == s["lock_sha256"] == encode.sha(dest / "lock.json")
            assert encode.sha(dest / f"{split}-matches.npz") == d["per_query_sha256"]
        with np.load(npz) as data:
            for name, summary in s["metrics"].items():
                x = data[name]
                assert x.shape == (s["queries"], 2) and np.isfinite(x).all()
                means = x.mean(axis=0, dtype=np.float64) * 100
                assert max(abs(means - [summary["mAP_pct"], summary["precision_pct"]])) < 3e-5
            primary = data[lock["primary"]][:, 0]
            comparisons = {}
            for baseline in ("text", "patch--visual", "delivery--fixed25", "native--fixed25", "patch--fixed50"):
                delta = primary-data[baseline][:, 0]
                comparisons[baseline] = {"delta_mAP_pp": 100*delta.mean(dtype=np.float64),
                    "class_ci95_pp":evaluate.cluster_interval(delta, data["class_id"])}
            result[split] = comparisons
    encode.write_json(dest/"paired-comparisons.json", result)


def archive(out, path):
    dest = out / "evaluation"
    validate_tables(out)
    files = (list(dest.glob("*.json")) + list(dest.glob("*.npz")) + list(dest.glob("*.png")) + list(out.glob("encoder-*.json"))
             + [out/"staged.json"] + list(out.glob("*.log")))
    files += [out/s/"rows.json" for s in ("seen",)+protocol.SPLITS]
    files += [out/s/"ready.json" for s in ("seen",)+protocol.SPLITS]
    files = sorted(files)
    manifest = {f.relative_to(out).as_posix():encode.sha(f) for f in files}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        for f in files:
            z.write(f, f.relative_to(out).as_posix())
        z.writestr("manifest.json", json.dumps(manifest, indent=2))
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        for name, expected in manifest.items():
            assert hashlib.file_digest(io.BytesIO(z.read(name)), "sha256").hexdigest() == expected
    print(path, path.stat().st_size, encode.sha(path), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--archive", type=Path)
    args = p.parse_args()
    if args.checkpoint:
        replay(args.out, args.checkpoint)
    if args.archive:
        archive(args.out, args.archive)
