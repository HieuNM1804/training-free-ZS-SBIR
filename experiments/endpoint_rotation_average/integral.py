"""Direct integrity checks on actual patch writes and numerical integration over joint frames."""

import argparse
import hashlib
from pathlib import Path

import torch
import numpy as np
from torch.nn import functional as F

from experiments.endpoint_rotation_average import study
from tf_sbir import endpoint_joint_rotation as model
from tf_sbir import spatial_axis_null as null
from tf_sbir import word_switch_plane as plane


ex, data = study.ex, study.data
DRAWS = 4096
PLAN = ("Geometry audit for the analytic group expectation. Two original photo sources per "
        "class, smallest SHA-256 of seed plus path. Check a common proper rotation of all "
        "49 contributions in ambient dimension 512 and simulate 4096 common frames per "
        "photo for every redraw of that photo. Compare the simulated mean squared response "
        "for actual matched names and the uniform word average to the closed form. "
        "Numerical validation only, no sampled rotations in ranking.")
FIELDS = ("analytic","observed","predicted","sd","uniform","uniform_sd","positive","concentration")
CHECKS = ("basis","frame","gram","sum","axes","norms","new_basis","rotated_projected",
          "actual_profiles","power","orthogonality")


def dot(a,b):
    return ((a-b).abs().max())


def select(paths,labels):
    return [i for k in np.unique(labels) for i in sorted(np.flatnonzero(labels==k),
            key=lambda j:hashlib.sha256(("rotation-42/"+paths[j]).encode()).digest())[:2]]


@torch.inference_mode()
def one(u0,u1,delta,words,original,oracle,coords,p,y,rng):
    axes = plane.basis(u0[None],u1[None])[0]
    b,f = null.features(u0[None],u1[None],delta[None])
    b,f = b[0],f[0]
    root,base = model.root_and_basis(f)
    def draw(n):
        return torch.randn(n,3,len(u0),device=u0.device,generator=rng,dtype=u0.dtype)
    frame = model.frames(axes,draw(1))[0]
    moved,aligned = model.rotate(delta,axes,base,frame,draw(1)[0,0])
    new,projected = null.features(u0[None],u1[None],moved[None])
    y0 = (100*(u0@words.T)).softmax(0)
    shifted = words-words[y0.argmax()]
    contrast = F.normalize(shifted-y0@shifted,dim=1,eps=1e-100).T
    actual = F.normalize(f@contrast,dim=0)
    weight = F.normalize(p*y[None],p=1,dim=1)
    obs = ((coords@actual).square()*weight).sum(1)
    analytic = ((coords@oracle)*coords).sum(1)
    errors = [dot(b,original["basis"]),dot(aligned,frame),dot(moved@moved.T,delta@delta.T),
              dot(moved.sum(0),delta.sum(0)),dot(moved@axes.T,delta@axes.T),
              dot(moved.norm(dim=1),delta.norm(dim=1)),dot(new[0],b),dot(projected[0],root@frame),
              dot(actual,original["profile_p"]),dot((coords@actual).square(),(coords@original["profile_p"]).square()),
              dot(frame@frame.T,torch.eye(3,device=frame.device,dtype=frame.dtype))]
    matched,uniform = [],[]
    for _ in range(DRAWS//256):
        # All 601 columns of a photo share a single frame per draw.
        a = model.frames(axes,draw(256))
        rotated = F.normalize((root@a)@contrast,dim=1)
        power = (coords@rotated).square()
        matched.append((power*weight).sum(2))
        uniform.append(power.mean(2))
    m,a = torch.cat(matched),torch.cat(uniform)
    return torch.stack((analytic,obs,m.mean(0),m.std(0),a.mean(0),a.std(0),
                        (obs>m).double().mean(0),weight.max(1).values),1), torch.stack(errors)


@torch.inference_mode()
def run(split,commit):
    data.setup()
    q,g,stored,m = study.load(split)
    _,_,ql,gl,paths,_,coverage = data.evaluate.load_split(data.base.CACHE,split)
    assert coverage==m["coverage"]
    src = ex.original.pilot.origin.previous.original.match(paths,ql,gl).cpu().numpy()
    sources = np.unique(src)
    choice = select([paths["photo"][j] for j in sources],gl.cpu().numpy()[sources])
    rows = sources[choice]
    reader = ex.original.common.capture.reader()
    words = data.word_banks()["target"].double()
    rng = torch.Generator(device="cuda").manual_seed(42)
    values,inds,errors = [],[],[]
    i = 0
    for pixels in ex.ar.earlier.batches([paths["photo"][j] for j in rows]):
        u0,u1,delta,_,_ = ex.switch.evidence.decompose(reader,pixels)
        for j in range(len(pixels)):
            row = rows[i]
            group = np.flatnonzero(src==row)
            oracle = stored["matrix"][row,m["models"].index("spherical")]
            original = {k:g[k][row].double() for k in ("basis","profile_p")}
            coords = q["detail"][group].double()@original["basis"]
            result,err = one(u0[j].double(),u1[j].double(),delta[j].double(),words,original,oracle,
                             coords,q["law"][group,6].double(),g["law"][row,3].double(),rng)
            values.append(result.cpu())
            errors.append(err.cpu())
            inds.append(group)
            i+=1
            if i%10==0:
                print(split,i,torch.stack(errors).amax(0).tolist(),flush=True)
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    ids = np.concatenate(inds)
    arrays = dict(query_index=ids,source_id=src[ids],class_id=ql[ids].cpu().numpy(),
                  selected=rows,values=torch.cat(values).numpy(),errors=torch.stack(errors).numpy())
    f = data.OUT/f"integral-{split}.npz"
    np.savez_compressed(f,**arrays)
    m["sources"].update(ex.original.common.sources(Path(__file__), Path(model.__file__),
                        Path(study.__file__), Path(study.prior.__file__), Path(study.model.__file__)))
    m.update(commit=commit,branch=study.BRANCH,design=PLAN,fields=FIELDS,checks=CHECKS,
             draws=DRAWS,npz_sha256=data.encode.sha(f))
    data.encode.write_json(f.with_suffix(".json"),m)
    print("ready",split,len(rows),len(ids),arrays["errors"].max(0).tolist(),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    parser.add_argument("commit")
    args = parser.parse_args()
    run(args.split,args.commit)
