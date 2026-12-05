"""Image-local pooling and word-conditioned regions from single-image patch messages."""

import argparse
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from experiments.latent_evidence import regions, study
from experiments.text_visual_fusion import encode
from tf_sbir.latent_evidence import Dictionaries, fixed_query


ARCHIVE = study.ROOT/"local"


def balanced(z, mass):
    # Solve min_h sum_i w_i (z_i.h-1)^2 + ||h||^2, with unit patch vectors and mean weight one.
    weight=(mass/mass.mean(1,keepdim=True)).sqrt()
    x=z*weight[:,:,None]
    gram=x@x.transpose(1,2)
    # These small positive-definite systems use LAPACK on the Kaggle host.
    system=gram.cpu().double()+torch.eye(gram.shape[1],dtype=torch.float64)
    dual=torch.cholesky_solve(weight.cpu().double().unsqueeze(2),torch.linalg.cholesky(system)).to(z)
    return F.normalize((x.transpose(1,2)@dual).squeeze(2),dim=1)


def eight(prob):
    weights,ids=prob.topk(8,dim=1)
    return weights/weights.sum(1,keepdim=True),ids


def localize(z, mass, likelihood, ids, scale):
    # p(location | noun, image), relative to the image's own patch contribution magnitudes.
    index=ids[:,None,:].expand(-1,z.shape[1],-1)
    logits=likelihood.gather(2,index)*scale + mass.clamp_min(1e-20).log()[:,:,None]
    return F.normalize(logits.softmax(1).transpose(1,2)@z,dim=2)


def per_view(bank,native,z,mass,role):
    dictionary=bank.sketch_words if role=="sketch" else bank.photo_words
    likelihood=z@dictionary.T
    temperature=bank.scale
    prior=mass/mass.sum(1,keepdim=True)
    raw=(temperature*(native@dictionary.T)).softmax(1)
    regional=torch.einsum("br,brc->bc",prior,(temperature*likelihood).softmax(2))
    posterior={"raw":raw,"region":regional}
    if role=="sketch":
        _,posterior["b1"]=fixed_query(bank.text,native)
    else:
        posterior["b1"]=raw
    data={"balanced":balanced(z,mass)}
    for name,p in posterior.items():
        weights,ids=eight(p)
        values=localize(z,mass,likelihood,ids,temperature)
        data[name+"_w"]=weights
        data[name+"_id"]=ids.short()
        data[name+"_v"]=values.half()
    return data


@torch.inference_mode()
def run(worker,workers):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    bank=Dictionaries(study.ROOT/"baselines/text601_k8_sum",next(Path("/kaggle/input").glob("*/*/clipvit32/ViT-B-32.pt")))
    cache=study.CACHE
    ARCHIVE.mkdir(exist_ok=True)
    total=json.loads((cache/"staged.json").read_text())["chunks"]
    code=encode.sha(__file__)+encode.sha(regions.__file__)+encode.sha(study.mechanism.__file__)
    for n in range(worker,total,workers):
        path=ARCHIVE/f"{n:04}.pt"
        names=json.loads((cache/f"chunk-{n:04}.json").read_text())
        signature=(encode.rows_digest(names),code)
        if path.is_file():
            assert tuple(torch.load(path,weights_only=True,mmap=True)["signature"])==signature
            continue
        region=study.ROOT/"regions"/f"{n:04}.pt"
        for _ in range(900):
            if region.exists():
                break
            time.sleep(1)
        rg=torch.load(region,weights_only=True,mmap=True)
        assert rg["signature"][0]==signature[0] and rg["signature"][-1]==encode.sha(regions.__file__)
        original=torch.load(cache/"features"/f"{n:04}.pt",weights_only=True,mmap=True)["fields"]["native"]
        data={}
        for role in ("sketch","photo"):
            members=[i for i,p in enumerate(names) if p.split("/")[1]==role]
            for start in range(0,len(members),80):
                ids=members[start:start+80]
                z=F.normalize(rg["vectors"][ids].cuda().float(),dim=2)
                result=per_view(bank,original[ids].cuda(),z,rg["mass"][ids].cuda(),role)
                for k,x in result.items():
                    if k not in data:
                        data[k]=torch.empty((len(names),*x.shape[1:]),dtype=x.dtype)
                    data[k][ids]=x.cpu()
        tmp=path.with_suffix(".partial")
        torch.save({"features":data,"signature":signature},tmp)
        tmp.replace(path)
        if n%32<workers: print(worker,n,flush=True)
    encode.write_json(ARCHIVE/f"worker-{worker}.json",{"worker":worker,"sources":code,"device":torch.cuda.get_device_name()})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--worker",type=int,required=True)
    parser.add_argument("--workers",type=int,default=2)
    a=parser.parse_args()
    run(a.worker,a.workers)
