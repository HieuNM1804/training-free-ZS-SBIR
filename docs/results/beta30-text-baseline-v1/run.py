"""Evaluate the selected text-only reference on the complete KD-SBIR splits."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys
import time

import torch

import reference_query as sweep

SPLITS = ("sketchy_1", "sketchy_2", "tuberlin")
OUTPUT = Path(__file__).resolve().parent
SWEEP_SOURCE = "ba204e4a4303d870e7a6e44e78fd69bf1a69ea303db8e6a5b4872e9470fc8b19"


@torch.inference_mode()
def main(splits):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    protocol = sweep.protocol()
    source_hash = hashlib.sha256(Path(sweep.__file__).read_bytes()).hexdigest()
    assert source_hash == SWEEP_SOURCE
    config = json.loads((sweep.B / "config.json").read_text())
    for name, expected in config["assets"].items():
        assert hashlib.sha256((sweep.B / name).read_bytes()).hexdigest() == expected
    counts = {r["split"]: r for r in json.loads((sweep.B / "reference-results.json").read_text())}
    supported = {"domain", "common", "input_basis", "input_scale", "atoms", "target", "output_basis", "output_scale"}
    constants = torch.load(sweep.B / "constants.pt", map_location="cuda", weights_only=True)
    model = SimpleNamespace(**{name: constants[name].double() for name in supported})
    del constants
    assert model.atoms.shape == model.target.shape == (601, 512)

    for split in splits:
        assert split in SPLITS
        start = time.monotonic()
        sketches, gallery, query_labels, gallery_labels, coverage = sweep.load_split(split)
        assert coverage == counts[split]["coverage"]
        query = sweep.query(model, sketches, k=8, beta=30.0)
        individual = torch.cat([sweep.query(model, row[None], 8, 30.0) for row in sketches[:17]])
        batch_error = float((individual - query[:17]).abs().max())
        assert batch_error < 1e-6
        ap, precision, map_k, p_k = sweep._retrieval_metrics(query, gallery, query_labels, gallery_labels, split)
        result = dict(
            method="text-only601-softmax-cosine", split=split, beta=30.0, k=8,
            queries=len(sketches), gallery=len(gallery), coverage=coverage, protocol=protocol,
            mAP=float(ap), precision=float(precision), map_k=map_k, p_k=p_k,
            full_benchmark=True, evaluator="unmodified KD-SBIR", batch_error=batch_error,
            text_only=True, transport_weight=0.0, sketch_residual_weight=0.0,
            inductive_inference=True, baseline_selected_after_unseen_sweep=True,
            training=False, gradients=False, augmentation=False, wordnet=False,
            query_source_sha256=source_hash, assets=config["assets"], seconds=time.monotonic() - start,
        )
        path = OUTPUT / f"{split}.json"
        temp = path.with_suffix(".tmp")
        with temp.open("x") as stream:
            json.dump(result, stream, indent=2)
        temp.replace(path)
        print(split, result["mAP"], result["seconds"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
