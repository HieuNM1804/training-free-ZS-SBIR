"""Encode actual pixel mixtures for the designed, random MI-O, and mass-matched contexts."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from geometry import p,read
from rival_context_readout import choose_contexts
from rival_image_cache import SHARED, WEIGHTS, configure, to_clip
from semantic_measurement_target import gallery_halves


ARMS = ("designed","random","mass_matched")
PARTS = 2
BATCH = 192


def stable_draw(words,fold,n):
    prefix=f"42/rival-context/{fold}/".encode()
    draws=[]
    for row in words:
        key=prefix+np.asarray(row,dtype="<i2").tobytes()
        draws.append(int.from_bytes(hashlib.sha256(key).digest()[:8],"little")%n)
    return np.asarray(draws,dtype=np.int64)


@torch.inference_mode()
def encode(split,part,alpha):
    configure()
    if not all((SHARED/f"ready-{i}.json").is_file() for i in range(4)):
        raise RuntimeError("Native RGB pixel cache is incomplete")
    model=torch.jit.load(str(WEIGHTS),map_location="cuda").eval()
    scale=float(model.logit_scale.exp())
    meta=torch.load(p/f"gain-budget-{split}.pt",map_location="cpu",weights_only=True)
    qi,gi=meta["query_ids"].numpy(),meta["gallery_ids"].numpy()
    _,xbank,fbank=read("sketch")
    _,image,_=read("photo")
    drawing,photo=[torch.load(p/f"{k}.pt",weights_only=True).cuda() for k in ("drawing","photo")]
    q=((scale*(xbank[qi]@drawing.T)).softmax(1)+(scale*(fbank[qi]@drawing.T)).softmax(1))/2
    bank=(scale*(image[gi]@photo.T)).softmax(1)
    names=q.argsort(dim=1,descending=True,stable=True)[:,:8]
    by_fold=gallery_halves(gi)
    members=[np.flatnonzero(by_fold==h) for h in (0,1)]
    banks=[bank[ix] for ix in members]
    xpix=np.load(SHARED/"sketch-pixels.npy",mmap_mode="r")
    ppix=np.load(SHARED/"photo-pixels.npy",mmap_mode="r")
    buffers={k:[] for k in ("query_ids","words","anchors","floor","mass","mixed")}
    chunks=np.array_split(np.arange((len(qi)+BATCH-1)//BATCH),PARTS)[part]
    torch.cuda.synchronize()
    t0=time.monotonic()
    for block in chunks:
        ix=np.arange(block*BATCH,min(len(qi),(block+1)*BATCH))
        words=names[ix]
        word_ids=words.cpu().numpy()
        sketch=torch.from_numpy(xpix[qi[ix]]).cuda().float()
        anchors,weakest,masses,responses=[],[],[],[]
        for fold in (0,1):
            members_here=members[fold]
            random=stable_draw(word_ids,fold,len(members_here))
            pick,lo,mass=choose_contexts(banks[fold],words[:,1:],torch.as_tensor(random,device="cuda"))
            anchor=members_here[pick.cpu().numpy()]
            anchors.append(anchor)
            weakest.append(lo.cpu())
            masses.append(mass.cpu())
            by_arm=[]
            for arm in range(len(ARMS)):
                photo_pixels=torch.from_numpy(ppix[gi[anchor[:,arm]]]).cuda().float()
                outputs=[]
                for qview in (sketch,sketch.flip([-1])):
                    blended=torch.lerp(photo_pixels,qview,alpha)
                    outputs.append(model.encode_image(to_clip(blended)).half().cpu())
                by_arm.append(torch.stack(outputs,dim=1))
            responses.append(torch.stack(by_arm,dim=1))
        buffers["query_ids"].append(torch.from_numpy(ix))
        buffers["words"].append(words.cpu())
        buffers["anchors"].append(torch.from_numpy(np.stack(anchors,axis=1)))
        buffers["floor"].append(torch.stack(weakest,dim=1))
        buffers["mass"].append(torch.stack(masses,dim=1))
        buffers["mixed"].append(torch.stack(responses,dim=1))
        if block==chunks[0] or block==chunks[-1] or (block-chunks[0])%10==0:
            print(json.dumps({"completed_batches":int(block-chunks[0]+1),"total_batches":len(chunks)}),flush=True)
    torch.cuda.synchronize()
    packed={key:torch.cat(value) for key,value in buffers.items()}
    packed.update(alpha=alpha,split=split,part=part,arms=list(ARMS),seed=42,
                  encoder_seconds=time.monotonic()-t0,image_reads=len(packed["words"])*len(ARMS)*2*2,
                  script_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  core_sha=hashlib.sha256((p/"rival_context_readout.py").read_bytes()).hexdigest())
    stem=f"rival-real-{split}-a{round(100*alpha):02d}-part{part}"
    temp=p/(stem+".tmp")
    torch.save(packed,temp)
    temp.replace(p/(stem+".pt"))
    print(json.dumps({"queries":len(packed["words"]),"reads":packed["image_reads"],"sec":packed["encoder_seconds"]}),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("split",choices=("sketchy_1","sketchy_2"))
    cli.add_argument("part",type=int,choices=range(PARTS))
    cli.add_argument("--alpha",type=float,default=.5)
    arg=cli.parse_args()
    if not 0<arg.alpha<=1:
        raise ValueError("Invalid mixing coefficient")
    encode(arg.split,arg.part,arg.alpha)
