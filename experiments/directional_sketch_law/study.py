"""Test a directional density against its infinitesimal response without tuning signal strength."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.depth_asymmetry_controls import denominator
from experiments.relation_origin import study as previous
from tf_sbir import directional_sketch_law as model
from tf_sbir.data import CLIP_MEAN,CLIP_STD,threaded_batches
from tf_sbir.relation_origin import scalar_code


data=previous.data
BRANCH="research/directional-sketch-law"


def sources():
    return {**denominator.sources(), **previous.previous.original.capture.common.sources(Path(__file__),Path(model.__file__))}


def fields(paths):
    v=previous.previous.original.capture.capture.reader().visual
    mu=torch.tensor(CLIP_MEAN,device="cuda")[:,None,None]
    sd=torch.tensor(CLIP_STD,device="cuda")[:,None,None]
    out=[]
    for b in threaded_batches(data.encode.Pixels(previous.CACHE/"pixels",paths),128,2,True):
        rgb=b.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255
        x=v.conv1((rgb-mu)/sd).flatten(2).transpose(1,2)+v.positional_embedding[1:]
        y=x.double()-x.double().mean(2,keepdim=True)
        out.append((y.square().mean(2)+v.ln_pre.eps).rsqrt())
    return torch.cat(out)


def summary(matrix,src,labels,gallery):
    return torch.cat([previous.rows(matrix[i:i+256],src[i:i+256],labels[i:i+256],gallery)
                      for i in range(0,len(labels),256)])


@torch.inference_mode()
def run(split,commit):
    data.setup()
    _,_,ql,gl,paths,classes,coverage=data.evaluate.load_split(previous.CACHE,split)
    n=len(ql)
    labels,gallery=ql.cuda(), gl.cuda()
    src=previous.previous.original.match(paths,ql,gl)
    grid=previous.capture.prior.method.PatchRelations(device="cuda")
    phi=fields(paths["sketch"])
    b=model.helmert(49,"cuda")
    direct=model.contrast(phi,b)
    code=scalar_code(phi,grid)
    basis=previous.previous.load(paths["photo"],split)
    gallery_codes={"residual":basis["joint"],"gram":basis["cka"]}
    del basis
    results,checks={},{}
    fields_out=dict(query_index=np.arange(n),class_id=ql.numpy(),source_id=src.cpu().numpy())
    # Reuse the same angular prior for actual and randomized correspondence.
    for mode,features in gallery_codes.items():
        spectra=[]
        worst=0.
        for chunk in features.split(512):
            delta,vec,err=model.spectrum(chunk,grid,mode,b)
            spectra.append((delta.float(),vec.float()))
            worst=max(worst,float(err))
        assert worst<1e-8
        print(mode,len(spectra),worst,flush=True)
        sanity=0.
        refine=0.
        for perm in (False,True) if mode=="residual" else (False,):
            u=model.contrast(phi[:,grid.order],b) if perm else direct
            hist=[]
            for i in range(0,n,256):
                sl=slice(i,i+256)
                blocks=[]
                for j,(delta,vec) in enumerate(spectra):
                    t,v=model.conditional_scores(u[sl].float(),delta,vec)
                    blocks.append(torch.stack([t,v],2))
                    if i==0 and not perm:
                        a,c,d=model.conditional_scores(u[sl][:16],delta.double(),vec.double(),(16,32))
                        sanity=max(sanity,float((a-t[:16]).abs().max()),float((c-v[:16]).abs().max()))
                        refine=max(refine,float((d-c).abs().max()))
                scores=torch.cat(blocks,1)
                hist.append(torch.stack([previous.rows(mat,src[sl],labels[sl],gallery)
                                         for mat in scores.unbind(2)],1))
                if not perm and mode=="residual":
                    # Infer the independent query scale from its projected energy.
                    z=direct[sl] @ b.T
                    pair=z[:,grid.left]*z[:,grid.right]
                    proj=pair-(pair@grid.site)@grid.site.T-(pair@grid.partial)@grid.partial.T
                    k=(48*50)**.5*proj.norm(dim=1,keepdim=True)
                    predicted=(code[sl]@features.T)*k
                    sanity=max(sanity,float((scores[:,:,0]-predicted).abs().max()))
                if i%4096==0:
                    print(mode,perm,i,sanity,refine,flush=True)
            output=torch.cat(hist)
            assert torch.isfinite(output).all()
            for tag,z in zip(("score","integrated"),output.unbind(1),strict=True):
                key=("wrong_" if perm else "")+mode+"_"+tag
                fields_out[key]=z.cpu().numpy()
                results[key]=dict(full=int((z[:,5]<11).sum()),within=int((z[:,4]<11).sum()),means=previous.avg(z))
                print(key,results[key],flush=True)
        checks[mode]=dict(eigen=worst,replay=sanity,quadrature=refine)
        del spectra
    base=summary(code@gallery_codes["residual"].T,src,labels,gallery)
    fields_out["cosine"]=base.cpu().numpy()
    results["cosine"]=dict(full=int((base[:,5]<11).sum()),within=int((base[:,4]<11).sum()),means=previous.avg(base))
    out=data.OUT/f"law-{split}.npz"
    np.savez_compressed(out,**fields_out)
    data.encode.write_json(out.with_suffix(".json"),dict(split=split,classes=classes,coverage=coverage,
        queries=n,photos=len(gl),commit=commit,seed=42,results=results,checks=checks,sources=sources(),
        branch=BRANCH,device=torch.cuda.get_device_name(),columns=previous.SINGLES,label_diagnostic=True,
        primary="residual_integrated", nodes=16,npz_sha256=data.encode.sha(out),
        rule="Test combined retrieval only if the integrated residual law beats the score in full-gallery source recall at ten on both splits."))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
