"""Test original-image centering against frozen rankings. All location data stay outside the model."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.static_patch_read import study
from experiments.last_query_specificity import study as earlier
from tf_sbir import sketch_centering as model

data = study.data
BRANCH = "research/sketch-centering"
PLAN = ("Does the fixed-query advantage decrease for naturally off-center sketches? "
        "Primary contrast: slope of AP change against distance to center within source, "
        "and within class controlling spread. Also analyze within-source top-10 change. "
        "Use the two existing patch-only conditions, no new ranking, no intervention, no tuning.")


def sources():
    return {**study.sources(),**earlier.sources(),**study.common.sources(Path(__file__),Path(model.__file__))}


@torch.inference_mode()
def run(split,commit):
    data.setup()
    _,_,ql,gl,paths,classes,coverage = data.evaluate.load_split(data.base.CACHE,split)
    arrays = dict(query_index=np.arange(len(ql)),class_id=ql.numpy())
    for name in ("sketch","photo"):
        items = []
        for i,b in enumerate(earlier.batches(paths[name])):
            items.append(model.measure(b))
            if i%128==0:
                print(name,i,flush=True)
        z = torch.cat(items)
        assert len(z)==len(paths[name]) and torch.isfinite(z).all()
        torch.testing.assert_close(z[:,2]**2+z[:,3]**2,z[:,4]**2)
        arrays[name] = z.cpu().numpy()
        print(name,z.mean(0),flush=True)
    src = study.pilot.origin.previous.original.match(paths,ql,gl)
    arrays["source_id"] = src.cpu().numpy()
    f = data.OUT/f"centering-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(seed=42,device=torch.cuda.get_device_name(),
        plan=PLAN,split=split,queries=len(ql),photos=len(gl),coverage=coverage,classes=classes,
        branch=BRANCH,sources=sources(),commit=commit,columns=model.COLUMNS,npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
