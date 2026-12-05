"""Stage the existing KD-SBIR splits on Kaggle scratch disk, once per image."""

import argparse
import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tf_sbir.data import UNSEEN_CLASSES


HERE = Path(__file__).resolve().parent
CHUNK = 512
SPLITS = ("seen", "sketchy_1", "sketchy_2", "tuberlin")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def catalog(root, mode, source, classes):
    # Only the split builder and the evaluator see class directory names.
    rows = []
    for role in ("sketch", "photo"):
        for category in classes:
            folder = root / role / category
            paths = sorted(p for p in folder.iterdir() if p.is_file())
            if mode == "seen":
                paths.sort(key=lambda p: digest(p.name.encode()))
                paths = paths[:64 if role == "sketch" else 128]
            if not paths:
                raise ValueError(f"Empty class folder {folder}")
            rows.extend(f"{source}/{p.relative_to(root).as_posix()}" for p in paths)
    return rows


def prepare(inputs, out, io_threads):
    roots = {"sketchy": inputs / "sketchy" / "Sketchy", "tuberlin": inputs / "tuberlin"}
    seen_classes = json.loads((HERE / "seen_split.json").read_text())["classes"]
    assert set(seen_classes).isdisjoint(set().union(*(UNSEEN_CLASSES[s] for s in SPLITS[1:])))
    out.mkdir(parents=True, exist_ok=True)
    indexed = set()
    chunk_id = 0
    with ThreadPoolExecutor(max_workers=io_threads) as pool:
        for split in SPLITS:
            source = "tuberlin" if split == "tuberlin" else "sketchy"
            classes = seen_classes if split == "seen" else UNSEEN_CLASSES[split]
            rows = catalog(roots[source], split, source, classes)
            split_dir = out / split
            split_dir.mkdir(exist_ok=True)
            write_json(split_dir / "rows.json", rows)
            fresh = [p for p in rows if p not in indexed]
            indexed.update(fresh)
            print(split, "rows", len(rows), "new images", len(fresh), flush=True)

            def copy(name):
                dataset, relative = name.split("/", 1)
                src = roots[dataset] / relative
                dst = out / "pixels" / name
                if dst.exists() and dst.stat().st_size == src.stat().st_size:
                    return
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_suffix(dst.suffix + ".part")
                shutil.copyfile(src, tmp)
                if tmp.stat().st_size != src.stat().st_size:
                    raise IOError(f"Incomplete copy of {src}")
                tmp.replace(dst)

            for start in range(0, len(fresh), CHUNK):
                chunk = fresh[start:start + CHUNK]
                ready = out / f"chunk-{chunk_id:04}.json"
                if ready.exists():
                    if json.loads(ready.read_text()) != chunk:
                        raise ValueError(f"Manifest mismatch at {ready}")
                else:
                    list(pool.map(copy, chunk))
                    write_json(ready, chunk)
                chunk_id += 1
                if chunk_id % 10 == 0:
                    print("chunks staged", chunk_id, flush=True)
            write_json(split_dir / "ready.json", {"through_chunk": chunk_id, "rows_sha256": digest("\n".join(rows).encode())})
    write_json(out / "staged.json", {"chunks": chunk_id, "unique_images": len(indexed)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--io-threads", type=int, default=32)
    args = parser.parse_args()
    prepare(args.inputs, args.out, args.io_threads)
