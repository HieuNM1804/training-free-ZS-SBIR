"""Confirm or reject the density comparison with fp64 and separate quadrature resolutions."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.directional_sketch_law import study
from tf_sbir import directional_quadrature as exact


data,previous,model=study.data,study.previous,study.model


def sources():
    return {**study.sources(),**previous.previous.original.capture.common.sources(
        Path(__file__),Path(exact.__file__))}


@torch.inference_mode()
def run(split,commit):
    data.setup()
    file=data.OUT/f"law-{split}.json"
    before=data.evaluate.read(file)
    assert before["sources"]==study.sources() and before["npz_sha256"]==data.encode.sha(file.with_suffix(".npz"))
    _,_,ql,gl,paths,classes,coverage=data.evaluate.load_split(previous.CACHE,split)
    src=previous.previous.original.match(paths,ql,gl)
    n=len(ql)
    labels,gallery=ql.cuda(),gl.cuda()
    grid=previous.capture.prior.method.PatchRelations(device="cuda")
    phi=study.fields(paths["sketch"])
    b=model.helmert(49,"cuda")
    gallery_codes=previous.previous.load(paths["photo"],split)
    results={}
    records=dict(query_index=np.arange(n),class_id=ql.numpy(),source_id=src.cpu().numpy())
    for mode,key in (("residual","joint"),("gram","cka")):
        spectra=[]
        for chunk in gallery_codes[key].split(512):
            delta,vec,err=model.spectrum(chunk,grid,mode,b)
            assert err<1e-9
            spectra.append((delta,vec))
        for perm in (False,True) if mode=="residual" else (False,):
            tag=("wrong_" if perm else "")+mode
            u=model.contrast(phi[:,grid.order],b) if perm else model.contrast(phi,b)
            history=[]
            worst=check=mass=0.
            for i in range(0,n,256):
                sl=slice(i,i+256)
                blocks=[]
                for delta,vec in spectra:
                    fine,coarse=exact.refined(u[sl],delta,vec,(64,32))
                    if i%4096==0:
                        ref=exact.refined(u[sl][:16],delta,vec,(128,))[0]
                        check=max(check,float((ref-fine[:16]).abs().max()))
                    blocks.append(torch.stack([fine,coarse],2))
                z=torch.cat(blocks,1)
                gap=(z[:,:,0]-z[:,:,1]).abs()
                worst=max(worst,float(gap.max()))
                mass+=float(gap.sum())
                history.append(torch.stack([previous.rows(x,src[sl],labels[sl],gallery)
                                            for x in z.unbind(2)],1))
                if i%4096==0:
                    print(tag,i,worst,check,flush=True)
            r=torch.cat(history)
            assert torch.isfinite(r).all()
            fine,coarse=r.unbind(1)
            records[tag]=fine.cpu().numpy()
            records[tag+"_coarse"]=coarse[:,4:6].cpu().numpy()
            flips=int(((fine[:,5]<11)!=(coarse[:,5]<11)).sum())
            results[tag]=dict(full=int((fine[:,5]<11).sum()),within=int((fine[:,4]<11).sum()),
                              means=previous.avg(fine),flips=flips,max_change=worst,mean_change=mass/(n*len(gl)),
                              audit128=check)
            print(tag,results[tag],flush=True)
        del spectra
    out=data.OUT/f"high-{split}.npz"
    np.savez_compressed(out,**records)
    data.encode.write_json(out.with_suffix(".json"),dict(split=split,classes=classes,coverage=coverage,
        seed=42,branch=study.BRANCH,commit=commit,device=torch.cuda.get_device_name(),results=results,
        sources=sources(),reference=data.encode.sha(file),queries=n,photos=len(gl),columns=previous.SINGLES,
        label_diagnostic=True,nodes=64,npz_sha256=data.encode.sha(out)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
