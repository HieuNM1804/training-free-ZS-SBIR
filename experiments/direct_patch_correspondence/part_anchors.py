"""Read a visual image independently in the space of the patch sets of all 4,096 seen photos."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from experiments.direct_patch_correspondence import study
from experiments.text_visual_fusion import encode,evaluate
from tf_sbir.text_visual_fusion import CHECKPOINT_SHA


DEST=study.ROOT/"part-anchors-fp32"
REFS=Path("/kaggle/working/fixed-photo-reference-sbir/results-standard-rows")


def triang(device):
    a,b=torch.triu_indices(512,512,device=device)
    return a,b,torch.where(a==b,1.,2.**.5)


def moment(z,w,tri):
    # The scaled upper triangular vector has the full matrix's Frobenius inner product.
    z=F.normalize(z.float(),dim=2)
    w=F.normalize(w.float(),p=1,dim=1)
    cov=z.transpose(1,2)@(w[:,:,None]*z)
    a,b,mul=tri
    return F.normalize(cov[:,a,b]*mul,dim=1).half()


def anchor_data():
    names=[p for p in evaluate.read(study.CACHE/"seen/rows.json") if p.split("/")[1]=="photo"]
    info=evaluate.read(REFS/"anchors.json")
    assert len(names)==info["rows"]==info["original"]==4096 and info["rows_excluded"]==0
    count=Counter()
    ordered=[]
    for p in names:
        ordered.append(hashlib.sha256((p+"\0"+str(count[p])).encode()).hexdigest())
        count[p]+=1
    assert encode.rows_digest(ordered)==info["reference_id_sha256"]
    z,w,_,_=study.read_patches(names,evaluate.read(study.CACHE/"seen/ready.json")["through_chunk"])
    return z,w,info


def reference(z,w,tri):
    n,m=w.shape
    pi=torch.randperm(n,generator=torch.Generator().manual_seed(42)).to(z.device)
    sample,location=torch.arange(n,device=z.device),torch.arange(m,device=z.device)
    # Each patch slot is permuted across reference rows. Its entire vector and its
    # original weight move together. All source patches and all source rows participate.
    mixed=(sample[:,None]+pi[:m][None,:])%n
    out={}
    for mode in ("original","scrambled"):
        pieces=[]
        for i in range(0,n,32):
            sl=slice(i,i+32)
            zz,ww=(z[sl],w[sl]) if mode=="original" else (z[mixed[sl],location],w[mixed[sl],location])
            pieces.append(moment(zz,ww,tri))
        out[mode]=torch.cat(pieces)
    return out


def gram(coords):
    n=len(coords)
    assert coords.dtype==torch.float32
    k=torch.cat([(x@coords.T).cpu() for x in coords.split(96)]).double()
    symmetry=float((k-k.T).abs().max())
    unit_error=float((k.diag()-1).abs().max())
    checked=coords[::127].double()
    exact_error=float((k[::127,::127]-(checked@checked.T).cpu()).abs().max())
    assert symmetry<1e-5 and unit_error<.002 and exact_error<2e-5,(symmetry,unit_error,exact_error)
    k=(k+k.T)/2
    mean=k.mean(0)
    centered=k-mean[None,:]-mean[:,None]+mean.mean()
    e,u=torch.linalg.eigh(centered)
    ridge=centered.trace()/n
    assert ridge>0
    return {"mean":mean.float(),"basis":u.float(),"eig":e.clamp_min(0).float(),"ridge":float(ridge),
        "rank_above_ridge":int((e>ridge).sum()),"min_numeric_eig":float(e.min()),
        "symmetry_error":symmetry,"self_norm_error":unit_error,"sample_fp64_error":exact_error}


@torch.inference_mode()
def run(worker):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    DEST.mkdir(exist_ok=True)
    z,w,info=anchor_data()
    tri=triang(z.device)
    ref={n:x.float() for n,x in reference(z,w,tri).items()}
    sig=encode.sha(__file__)+study.REGION_SHA+info["bank_sha256"]
    if worker==0:
        stats={n:gram(v) for n,v in ref.items()}
        f=DEST/"geometry.pt"
        tmp=f.with_suffix(".partial")
        torch.save({"signature":sig,"stats":stats},tmp)
        tmp.replace(f)
        print("geometry",{n:s["rank_above_ridge"] for n,s in stats.items()},flush=True)
    start=time.monotonic()
    for i in range(worker,evaluate.read(study.CACHE/"staged.json")["chunks"],2):
        paths=evaluate.read(study.CACHE/f"chunk-{i:04}.json")
        f=DEST/f"{i:04}.pt"
        signature=(encode.rows_digest(paths),sig)
        if f.exists():
            assert tuple(torch.load(f,mmap=True,weights_only=True)["signature"])==signature
            continue
        raw=torch.load(study.REGION_DIR/f"{i:04}.pt",mmap=True,weights_only=True)
        assert tuple(raw["signature"])==(encode.rows_digest(paths),CHECKPOINT_SHA,study.REGION_SHA)
        vals={n:[] for n in ref}
        for j in range(0,len(paths),32):
            sl=slice(j,j+32)
            a=moment(raw["vectors"][sl].cuda(),raw["mass"][sl].cuda(),tri).float()
            for name,coords in ref.items():
                v=a@coords.T
                assert v.min()>=-.001 and v.max()<=1.002
                vals[name].append(v.half().cpu())
        out={n:torch.cat(v) for n,v in vals.items()}
        tmp=f.with_suffix(".partial")
        torch.save({"signature":signature,"values":out},tmp)
        tmp.replace(f)
        if i%24<2:print(worker,i,round(time.monotonic()-start,1),flush=True)
    encode.write_json(DEST/f"worker-{worker}.json",{"hardware":torch.cuda.get_device_name(),"signature":sig})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--worker",type=int,required=True)
    run(p.parse_args().worker)
