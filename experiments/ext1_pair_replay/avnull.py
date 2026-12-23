"""Exact independence moment of the fixed-prefix read. No sorting changes to the benchmark."""
import torch,numpy as np
from torch.nn.functional import normalize
from .head_pairs import io,freeze,bracket
from .ref_bilinear import signed_root

def moments(val,att,W):
    V=val.transpose(1,2).flatten(2);B=att.mT.repeat_interleave(64,2)
    Z=(V*B)@W;U=V@W
    E=W.T@((V.mT@V)*(B.mT@B)/49)@W
    return Z.mT@Z,E,U.mT@U

def score(K,p):
    A=normalize(signed_root(K.float()).flatten(1)).reshape(-1,512,512)
    return torch.cat([((A@t.T)*t.T).sum(1) for t in p.split(1024)],1)

@torch.inference_mode()
def run():
    io.setup();v,o,op,meta=freeze.cached('sketch');W=freeze.linear(torch.eye(768,device='cuda',dtype=torch.float64),{k:t.double() for k,t in op.items()})
    p=normalize(signed_root(freeze.source('photo')[0]['visual'].cuda()));_,g,s=io.labels();g,s=g.cuda(),s.cuda();rows=[]
    for k in range(0,len(v),64):
        sl=slice(k,k+64);V=v[sl].cuda().double();B=o['attention'][sl].cuda().double();O,E,U=moments(V,B,W)
        if k==0:
            Y=(B[0].T[:,None,:,None]*V[0].transpose(0,1)[None]).flatten(2)@W
            Y=Y.flatten(0,1);err=(Y.T@Y/49-E[0]).abs().max().item();assert err<1e-8
        S=score(O,p);i,j,l,h,_,gap=bracket(S,g[None,:]==g[s[sl],None]);keep=j!=s[sl][i];data=[]
        for A in (score(E,p),score(U,p),S):
            def win(t):return (t>0).double()+.5*(t==0)
            wrong=(win(A[i,l]-A[i,j])+win(A[i,h]-A[i,j]))*.5;parts=[]
            for eps in (.001,.0001):
                mask=keep&(gap<=eps);parts.append(torch.stack([torch.bincount(i[mask],weights=wrong[mask],minlength=len(V)),torch.bincount(i[mask],minlength=len(V))],1))
            data.append(torch.stack(parts,1))
        rows.append(torch.stack(data,1).cpu())
        if k%4096==0:print(k,err,flush=True)
    np.savez_compressed(io.OUT/'avnull.npz',x=torch.cat(rows).numpy(),err=err,cache=meta['sha256'],code=io.sha(__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
