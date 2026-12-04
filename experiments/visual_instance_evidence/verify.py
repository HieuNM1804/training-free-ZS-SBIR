"""Replay the two-by-two assignments and check the paired conditional evidence."""
from pathlib import Path
from types import SimpleNamespace
import json
import zipfile

import numpy as np
import torch
from torch.nn.functional import normalize

from instance_crossover import HERE, PREVIOUS, reference, sha, source_geometry


def verify(split, base):
    obs = json.loads((HERE / (split + ".json")).read_text())
    output = HERE / (split + "-evidence.pt")
    archive = PREVIOUS / (split + "-evidence.pt")
    assert sha(output) == obs["evidence_sha256"] and sha(archive) == obs["source_evidence_sha256"]
    ev = torch.load(output, map_location="cpu", weights_only=True)
    old = torch.load(archive, map_location="cpu", weights_only=True)["diagnostic"]
    sketch, photos, y, target, _ = reference.load_split(split)
    ids = ev["indices"]
    assert ids.equal(old["indices"]) and len(ids.unique()) == len(ids) == 512
    assert y[ids].equal(ev["labels"])
    for name, rows in ev["donors"].items():
        valid = rows >= 0
        assert len(rows[valid].unique()) == obs["unique_donors"][name]
        if name == "original":
            assert rows.equal(ids)
        elif name.startswith("wrong_"):
            assert (y[rows[valid]] != y[ids[valid]]).all()
        else:
            assert (rows[valid] != ids[valid]).all() and y[rows[valid]].equal(y[ids[valid]])
    conditions = obs["conditions"]
    for scope, rows in ev["category"].items():
        counts = ev["counts"][scope]
        assert int(counts.sum()) == obs["positives"][scope]
        j = conditions.index("text")
        assert (rows[counts > 0,j] == .5).all() and rows[counts == 0,j].isnan().all()
        summaries = obs["category_controls"][scope]
        for j, name in enumerate(conditions):
            vals = rows[:, j]
            mask = vals.isfinite()
            assert ((vals[mask] >= 0) & (vals[mask] <= 1)).all()
            assert int(mask.sum()) == summaries["conditions"][name]["queries"]
            assert abs(float(vals[mask].mean()) - summaries["conditions"][name]["query_mean"]) < 1e-12
        for name, data in summaries["paired_differences"].items():
            a,b = name.split("_minus_")
            diff = rows[:,conditions.index(a)] - rows[:,conditions.index(b)]
            assert abs(float(diff.nanmean()) - data["query_mean"]) < 1e-12
    gaps = ev["gaps"][ev["gaps"].isfinite()]
    assert abs(float(gaps.mean()) - obs["matched_text_absolute_gap"]["mean"]) < 1e-12
    checks = dict(queries=len(ids), regions=len(ev["category"]), verified_rank_counts=True, verified_donors=True)
    if "assignment" not in ev:
        assert split == "tuberlin"
        return checks
    paired = ev["assignment"]
    rows = paired["rows"]
    partners = paired["partners"]
    pids = paired["photo_ids"]
    assert pids.equal(old["donors"]["paired"])
    assert (pids[rows] != pids[partners]).all() and target[pids].equal(y[ids])
    assert ids[partners].equal(ev["donors"]["other_same_class"][rows])
    original = normalize(sketch[ids].double())
    g = normalize(photos[pids].double())
    native = ((original[rows] - original[partners]) * (g[rows] - g[partners])).sum(1)
    assert (native.cpu() - paired["deltas"]["native"]).abs().max() < 1e-10
    q = reference.query(base, sketch[ids], k=8, beta=30.)
    text = ((q[rows] - q[partners]).double() * (photos[pids[rows]] - photos[pids[partners]]).double()).sum(1)
    assert (text.cpu()-paired["deltas"]["text"]).abs().max() < 2e-6
    u = source_geometry(sketch[ids], base)
    z = source_geometry(photos[pids], base)
    support = (u @ base.atoms.T).topk(8).indices
    errors = []
    for pos in np.linspace(0,len(rows)-1,32,dtype=int):
        i,j = int(rows[pos]),int(partners[pos])
        mat = []
        for a in (i,j):
            atoms = base.atoms[support[a]]
            gram = torch.linalg.pinv(atoms @ atoms.T, hermitian=True)
            readings = torch.cat((u[a:a+1],z[[i,j]]))
            ortho = normalize(readings - ((readings @ atoms.T) @ gram) @ atoms)
            mat.append(ortho[1:] @ ortho[0])
        val = float(mat[0][0] - mat[0][1] - mat[1][0] + mat[1][1])
        errors.append(abs(val-float(paired["deltas"]["residual"][pos])))
    assert max(errors) < 1e-9
    for subset, conditions in obs["same_class_instance_assignment"].items():
        chosen = paired["deltas"]["text"] <= 0 if subset == "text_failed_or_tied" else torch.ones_like(rows,dtype=torch.bool)
        for name, data in conditions.items():
            wins = (paired["deltas"][name][chosen].sign()+1)/2
            assert len(wins) == data["queries"] and abs(float(wins.mean()) - data["query_mean"]) < 1e-12
    return dict(**checks, independent_native_text_assignments=len(rows), independent_residual_assignments=len(errors),
                max_residual_error=max(errors))


if __name__ == "__main__":
    assert all(json.loads((HERE / f"study-{i}-exit.json").read_text())["exit_code"] == 0 for i in range(2))
    names = ["study-manifest.json","study-launch.json","study-0-exit.json","study-1-exit.json","verify.py"]
    manifest = json.loads((HERE / "study-manifest.json").read_text())
    assert all(sha(HERE / n) == d for n,d in manifest["hashes"].items())
    names.extend(manifest["hashes"])
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tensors = torch.load(reference.B/"constants.pt",map_location="cuda",weights_only=True)
    model = SimpleNamespace(**{n:t.double() for n,t in tensors.items() if not n.startswith("rotation_")})
    checks = {}
    for s in ("sketchy_1","sketchy_2","tuberlin"):
        checks[s] = verify(s,model)
        names.extend((s + ".json",s + "-evidence.pt"))
    (HERE/"validation.json").write_text(json.dumps(checks,indent=2))
    names.append("validation.json")
    part = HERE/"evidence.partial"
    with zipfile.ZipFile(part,"w",zipfile.ZIP_DEFLATED) as z:
        for n in names:
            z.write(HERE/n,n)
        z.writestr("manifest.json",json.dumps({n:sha(HERE/n) for n in names},indent=2))
    part.replace(HERE/"evidence.zip")
    print("VERIFIED",sha(HERE/"evidence.zip"),checks,flush=True)
