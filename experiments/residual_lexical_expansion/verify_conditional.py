"""Validate and package the score-matched visual diagnostic independently of its runtime."""
from pathlib import Path
import hashlib
import json
import zipfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
NAMES = ("text", "native", "calibrated", "span", "residual", "matched_null")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(split):
    filename = split + "-conditional"
    data = torch.load(HERE / (filename + ".pt"), map_location="cpu", weights_only=True)
    obs = json.loads((HERE / (filename + ".json")).read_text())
    source = HERE / (split + "-evidence.pt")
    assert obs["source_evidence_sha256"] == digest(source)
    assert obs["participant_evidence_sha256"] == digest(HERE / (filename + ".pt"))
    original = torch.load(source, map_location="cpu", weights_only=True)["diagnostic"]
    assert data["indices"].equal(original["indices"]) and len(data["indices"].unique()) == 512
    assert max(obs["max_energy_error"], obs["max_orthogonality_error"]) < 1e-10
    assert obs["eligible_for_method_table"] is False
    checked = {}
    for region, values in data["regions"].items():
        counts = values["counts"]
        mask = counts > 0
        rep = obs["regions"][region]
        assert len(mask) == 512 and int(mask.sum()) == rep["usable_queries"]
        assert int(counts.sum()) == rep["bracketed_positives"]
        assert torch.all(counts >= 0)
        if region == "precision_cutoff":
            assert torch.all(counts <= obs["cutoff"] - 2)
        assert values["labels"].equal(original["labels"])
        scores = values["concordance"][mask]
        margins = values["margin"][mask]
        assert scores.isfinite().all() and scores.min() >= 0 and scores.max() <= 1
        assert (scores[:, 0] == .5).all() and margins[:, 0].abs().max() < 1e-12
        assert values["concordance"][~mask].isnan().all()
        assert values["margin"][~mask].isnan().all()
        for j, n in enumerate(NAMES):
            summary = rep["methods"][n]
            assert abs(float(scores[:, j].mean()) - summary["concordance"]) < 1e-12
            assert abs(float(margins[:, j].mean()) - summary["interpolated_margin"]) < 1e-12
        y = values["labels"][mask].numpy()
        classes = np.unique(y)
        for name, delta in rep["residual_minus"].items():
            diff = (scores[:, NAMES.index("residual")] - scores[:, NAMES.index(name)]).numpy()
            assert abs(float(diff.mean()) - delta["query_mean"]) < 1e-12
            means = np.array([diff[y == c].mean() for c in classes])
            assert abs(means.mean() - delta["class_macro"]) < 1e-12
            sizes = np.array([(y == c).sum() for c in classes])
            sample = np.random.default_rng(415).integers(len(classes), size=(5000, len(classes)))
            estimates = np.average(means[sample], axis=1, weights=sizes[sample])
            np.testing.assert_allclose(np.quantile(estimates, [.025, .975]), delta["class_cluster_CI95"], atol=1e-12)
        checked[region] = dict(usable=int(mask.sum()), positives=int(counts.sum()), exact_text_half=True,
                               measures_recomputed=len(NAMES), cluster_intervals_recomputed=len(rep["residual_minus"]))
    return checked


if __name__ == "__main__":
    manifest = json.loads((HERE / "conditional-manifest.json").read_text())
    assert all(digest(HERE / n) == sha for n, sha in manifest["hashes"].items())
    assert all(json.loads((HERE / f"conditional-{gpu}-exit.json").read_text())["exit_code"] == 0 for gpu in range(2))
    names = ["conditional-manifest.json", *manifest["hashes"], "verify_conditional.py", "conditional-launch.json",
             "conditional-0-exit.json", "conditional-1-exit.json"]
    summaries = {}
    for s in ("sketchy_1", "sketchy_2", "tuberlin"):
        summaries[s] = verify(s)
        names.extend((s + "-conditional.json", s + "-conditional.pt"))
    (HERE / "conditional-validation.json").write_text(json.dumps(summaries, indent=2))
    names.append("conditional-validation.json")
    partial = HERE / "conditional-evidence.partial"
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED) as archive:
        for n in names:
            archive.write(HERE / n, n)
        archive.writestr("manifest.json", json.dumps({n: digest(HERE / n) for n in names}, indent=2))
    partial.replace(HERE / "conditional-evidence.zip")
    print("VERIFIED", digest(HERE / "conditional-evidence.zip"), summaries)
