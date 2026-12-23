"""Crossed controls for the fixed prefix, diagnostic only."""
import torch,numpy as np
from .head_pairs import io,freeze
from experiments.ext1_visual_error_audit.mvp import score
@torch.inference_mode()
def run():
    io.setup();features=[];hashes=[];err=0.
    for side in ['sketch','photo']:
        V,old,op,log=freeze.cached(side);hashes.append(log['sha256']);out=[]
        for i in range(0,len(V),128):
            sl=slice(i,i+128);a=old['attention'][sl].cuda();v=V[sl].cuda()
            def read(w):return torch.nn.functional.normalize(freeze.pool(v,w,op))
            q=old['visual'][sl].cuda();err=max(err,(q-read(a)).abs().max().item())
            out.append(torch.stack([read(torch.ones_like(a)/49),read(a.mean(1,True).expand_as(a)),q]))
        features.append(dict(zip('uma',torch.cat(out,1))))
    assert err<1e-5
    Q,P=features;_,gl,src=io.labels();y=gl[src];rows=[]
    ids=src.unique().cuda();L=gl.cuda();j=torch.arange(len(gl),device='cuda')
    for tag in ['mm','ma','am','aa']:
        q,p=tag;part=[]
        for i in range(0,len(y),64):
            sl=slice(i,i+64);s=Q[q][sl]@P[p].T;target=src[sl,None].cuda()
            ref=s.gather(1,target);same=L==y[sl,None].cuda()
            tie=(s==ref)&(j!=target);gt=s>ref;stable=gt|(tie&(j<target))
            def counts(w):return [(w*same).sum(1),(w*~same).sum(1)]
            a,b=counts(stable);c,e=counts(gt+.5*tie)
            peer=(ids!=target)&same[:,ids]
            order=s.masked_fill(~same,-torch.inf).argsort(dim=1,descending=True,stable=True)
            ranks=order.argsort(dim=1)+1
            assert (ranks.gather(1,target).flatten()==a+1).all()
            def avg(u):return (u[:,ids].double()*peer).sum(1)/peer.sum(1)
            part.append(torch.stack([a,b,c,e,same.sum(1)-1,(~same).sum(1),avg(ranks.double().reciprocal()),avg(ranks<=10),avg(ranks-1)],1).cpu())
        rows.append(torch.cat(part).numpy());print(tag,rows[-1].mean(0,dtype=float))
    np.savez_compressed(io.OUT/'route_race.npz',x=np.stack(rows),cache=hashes,err=err,code=io.sha(__file__),ref=io.sha(io.OUT/'route_rank.npz'))
if __name__=='__main__':run()
