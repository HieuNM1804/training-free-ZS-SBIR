from pathlib import Path
import sys
import torch
P=Path('/kaggle/working/clip-rank')
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'finch-group-diagnosis')]
import data
from metrics import evaluate

@torch.inference_mode()
def score(q,g,ql,gl,selected,captions):
    db=torch.load(P/'drawing.pt',weights_only=True).cuda()
    pb=torch.load(P/'photo.pt',weights_only=True).cuda()
    q=q.cuda();g=g.cuda();captions=captions.cuda()
    qp=(100*q@db.T).softmax(-1).mean(1)[selected]
    gp=(100*g@pb.T).softmax(-1)
    cp=(100*captions@pb.T).softmax(-1)
    perm=torch.randperm(len(selected),generator=torch.Generator().manual_seed(137))
    pairs=dict(baseline=(qp,gp),visual=(q[selected,0],g),caption_visual=(captions[:-1],g),caption_semantic=(cp[:-1],gp),shuffled_visual=(captions[:-1][perm],g),shuffled_semantic=(cp[:-1][perm],gp),blank_visual=(captions[-1:].expand(len(selected),-1),g),blank_semantic=(cp[-1:].expand(len(selected),-1),gp))
    return pairs,perm

@torch.inference_mode()
def evaluate_pairs(pairs,ql,gl,split):
    reports={};saved={};checks={};base=None
    for name,(a,b) in pairs.items():
        ap,pr,checks[name]=evaluate(a,b,ql,gl,split)
        if base is None:base=ap
        reports[name]=data.summary(ap,pr,base)
        saved[name+'_ap']=ap;saved[name+'_precision']=pr
        print(name,reports[name],flush=True)
    return reports,saved,checks
