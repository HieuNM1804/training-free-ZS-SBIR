"""Pull back the image metric through a frozen visual projection, without image statistics."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.attention_contrast import evaluate_heads as head
from experiments.text_visual_fusion import encode,evaluate
from tf_sbir.text_visual_fusion import TextQuery,check_file,CHECKPOINT_SHA


def sources():
    return {**head.sources(),str(Path(__file__).relative_to(head.heads.ROOT)):encode.sha(__file__)}


def matrices():
    path=next(Path("/kaggle/input").glob("*/*/clipvit32/ViT-B-32.pt"))
    check_file(path,CHECKPOINT_SHA)
    m=torch.jit.load(str(path),map_location="cpu").eval().visual
    proj=m.proj.double()
    output=m.ln_post.weight.double()[:,None]*proj
    output=output-output.mean(0,keepdim=True)
    att=m.transformer.resblocks._modules["11"].attn
    wv=att.in_proj_weight.double().chunk(3)[2]
    out_heads=(att.out_proj.weight.double().T@proj).reshape(12,64,512)
    # Independent standardized head inputs. Sum the 12 induced metric matrices, without cross terms.
    value=torch.matmul(wv.reshape(12,64,768).transpose(1,2),out_heads).reshape(-1,512)
    result={}
    for name,matrix in (("projector",output),("patch_map",value)):
        eig,axes=torch.linalg.eigh(matrix.T@matrix)
        assert eig[0]>0
        a=eig.sqrt()
        # Scalar normalization has no effect on the reported cosine.
        a=a/torch.exp(a.log().mean())
        result[name]=((axes*a)@axes.T,(axes/a)@axes.T)
    return result


@torch.inference_mode()
def run(split,phase):
    torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if split=="tuberlin":
        decision=evaluate.read(head.OUT/"decision.json");assert decision["projector_sources"]==sources() and phase=="full"
    q,g,ql,gl,rows,classes,coverage=evaluate.load_split(head.heads.CACHE,split)
    idx=np.arange(len(ql))
    if phase=="pilot" and split!="seen":
        groups={}
        for i,p in enumerate(rows["sketch"]):groups.setdefault(p.split("/")[2],[]).append(i)
        idx=np.sort([i for ids in groups.values() for i in sorted(ids,key=lambda j:hashlib.sha256(
           ("latent-42/"+rows["sketch"][j]).encode()).digest())[:32]])
    q={k:x[idx] for k,x in q.items()};ql=ql[idx]
    tq=TextQuery(evaluate.ATOM_BANK);t=torch.cat([tq.describe(x)[0] for x in q["native"].split(128)])
    m,p=(200,200) if split=="sketchy_2" else (0,100)
    tables={}
    err=0.
    for source,(matched,inv) in matrices().items():
        for mode,transform,dual in (("inverse",inv,matched),("matched",matched,inv)):
            H=transform.float().cuda();D=dual.float().cuda()
            tt=F.normalize(t@D,dim=1);gt=F.normalize(g["native"]@H,dim=1)
            vq=F.normalize(q["patch"]@H,dim=1);vg=F.normalize(g["patch"]@H,dim=1)
            num=(t[:12]@D)@(g["native"][:20]@H).T
            err=max(err,float((num-t[:12]@g["native"][:20].T).abs().max()))
            assert err<2e-5
            vals={}
            for lo in range(0,len(ql),64):
                sl=slice(lo,lo+64)
                bb=t[sl]@g["native"].T; old=q["patch"][sl]@g["patch"].T
                dv=vq[sl]@vg.T;dt=tt[sl]@gt.T
                scores={source+"/"+mode+"/"+k:x for k,x in (
                    ("image",dv),("dual_text",dt),("original_b1",.75*bb+.25*dv),("dual_b1",.75*dt+.25*dv))}
                if not tables:scores.update({"baseline1":bb,"previous":.75*bb+.25*old})
                for n,x in scores.items():
                    x=x.cpu()
                    a=evaluate.batched_metrics(x,ql[sl],gl,m,p)
                    if lo==0:
                        ref=evaluate.evaluate_batch([(x[0],ql[lo])],gl,m,p)
                        assert (ref[0]-a[0]).abs().max()<1e-6
                    vals.setdefault(n,[]).append(a)
            tables.update({n:torch.cat(v).numpy() for n,v in vals.items()})
            print(split,source,mode,{n:round(tables[n][:,0].mean()*100,3) for n in vals},flush=True)
    file=head.OUT/f"projector-{phase}-{split}.npz"
    np.savez_compressed(file,**tables,class_id=ql.numpy(),query_index=idx)
    encode.write_json(file.with_suffix(".json"),{"sources":sources(),"scores":{n:(v.mean(0,dtype=np.float64)*100).tolist()
        for n,v in tables.items()},"split":split,"phase":phase,"queries":len(ql),"photos":len(gl),"classes":classes,
        "coverage":coverage,"max_dual_numerator_error":err,"npz_sha256":encode.sha(file),"hardware":torch.cuda.get_device_name()})


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--split",choices=("seen",)+head.SPLITS,required=True)
    p.add_argument("--phase",choices=("pilot","full"),default="pilot")
    args=p.parse_args();run(args.split,args.phase)
