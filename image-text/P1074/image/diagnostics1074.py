# Label-dependent diagnostics. Only called by evaluator after all scores are locked.
import torch as t
import numpy as np
REFS=(17,1,2,5,18,21,22,23,24,7)
STUDY=(25,26,27,28,29,30,31,32)

def pairs(scores,pos,neg,src):
    u=scores.cuda()
    v=((u+1)*.5).clamp(t.finfo(t.float32).eps,1.)
    x,y=v[:,pos],v[:,neg]
    groups=t.as_tensor(np.where(pos==src,3,0),device='cuda')
    ranks=t.as_tensor(((scores[17]+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(len(v[0])).indices.argsort().numpy()[pos]+1,device='cuda')
    groups=t.where(groups==3,groups,(ranks>200).long()+(ranks>1000).long())
    chunks=[]
    for i in range(0,len(pos),256):
        p=x[:,i:i+256,None]; n=y[:,None,:]
        lo=(p[list(REFS)]<n[list(REFS)]).all(0)
        hi=(p[list(REFS)]>n[list(REFS)]).all(0)
        p1=p[list(STUDY)]; n1=n[list(STUDY)]
        win=p1>n1; loss=p1<n1
        a=(p[17]<n[17]); b=(p[17]>n[17])
        vals=[(win&lo),(loss&hi),(~(win|loss)&lo),(~(win|loss)&hi),win&a,loss&b]
        sums=[z.sum(-1,dtype=t.int32) for z in vals]
        extra=[z.sum(-1,dtype=t.int32).expand(len(STUDY),-1) for z in [lo,hi]]
        chunks.append(t.stack(sums+extra,2))
    cnt=t.cat(chunks,1).float()
    # CPU int64 for exact counts, including classes with many negatives.
    c=cnt.cpu().numpy().astype(np.int64);g=groups.cpu().numpy()
    return np.stack([c[:,g==h].sum(1) for h in range(4)])
