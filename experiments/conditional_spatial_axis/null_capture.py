"""Probe how much of the permutation mean comes from a text-free spatial null."""

import argparse
from pathlib import Path
from collections import defaultdict

import torch

from experiments.conditional_spatial_axis import study
from tf_sbir import spatial_axis_null as model

ex, data = study.ex, study.data
CACHE = Path("nuisance")
PLAN = ("Post-vote mechanism checks only. Factor the mean over 601 probability-independent "
        "axes into spherical output directions, dictionary covariance, and displacement "
        "of the origin by pre-message CLIP probabilities. H1: the displaced Gaussian "
        "matching two moments predicts the empirical word second moment better than the "
        "centered Gaussian and the no-dictionary spherical probe in mean squared Frobenius "
        "error. H2: removing the displacement costs more than removing covariance shape, "
        "averaging both orders. H3: the shifted Gaussian retains over half of the "
        "dictionary advantage above chance in source vs source wins and beats the "
        "spherical probe. Report the restricted pilot AP controls, no model selection.")


def sources():
    return {**study.sources(),**ex.original.common.sources(Path(__file__), Path(model.__file__),
            Path(model.integration.__file__),Path(study.__file__))}


@torch.inference_mode()
def run(split, commit):
    data.setup()
    _, _, ql, gl, paths, _, coverage = data.evaluate.load_split(data.base.CACHE,split)
    ex.CACHE = Path("/kaggle/working/spatial-evidence-crossover/encoded")
    m = data.evaluate.read(ex.CACHE/f"{split}.json")
    assert coverage==m["coverage"]
    reader = ex.original.common.capture.reader()
    words = data.word_banks()["target"]
    fields = defaultdict(list)
    for i,pixels in enumerate(ex.ar.earlier.batches(paths["photo"])):
        u0,u1,delta,_,_ = ex.switch.evidence.decompose(reader,pixels)
        basis,matrix,err = model.analyze(u0,u1,delta,words)
        fields["basis"].append(basis.cpu())
        fields["matrix"].append(matrix.cpu())
        fields["err"].append(err.cpu())
        if i%64==0:
            print(split,i,"errors",err.tolist(),flush=True)
    assert not any(v.requires_grad or v.grad is not None for v in reader.visual.parameters())
    error = torch.stack(fields["err"]).amax(0)
    assert error.max()<1e-5,error
    CACHE.mkdir(exist_ok=True)
    path = CACHE/f"{split}.pt"
    torch.save({k:torch.cat(fields[k]) for k in ("basis","matrix")},path)
    m.update(capture_commit=commit,branch=study.BRANCH,sources=sources(),inquiry=PLAN,models=model.KEYS,
             error=error.tolist(),matrix_sha256=data.encode.sha(path))
    data.encode.write_json(path.with_suffix(".json"),m)
    print("ready",split,path.stat().st_size,error.tolist(),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("sketchy_1","sketchy_2"))
    parser.add_argument("commit")
    args = parser.parse_args()
    run(args.split,args.commit)
