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
    for tag in ['mm','aa']:
        q,p=tag;part=[]
        for i in range(0,len(y),64):
            sl=slice(i,i+64);s=Q[q][sl]@P[p].T;target=src[sl,None].cuda()
            ref=s.gather(1,target);same=L==y[sl,None].cuda()
            tie=(s==ref)&(j!=target);gt=s>ref;stable=gt|(tie&(j<target))
            part.append((same&stable).cpu())
        rows.append(torch.cat(part))
    x=torch.stack(rows).numpy();ref=np.load(io.OUT/'route_race.npz')['x'][[0,3],:,0]
    assert np.array_equal(x.sum(2),ref)
    half=np.load(io.OUT/'halves.npz')['half'][src.numpy()];lab=y.numpy();orig=src.numpy()
    out=np.zeros((len(y),2,2,4));cnt=np.bincount(orig)
    for cls in range(25):
        for part in [0,1]:
            i=np.flatnonzero((lab==cls)&(half==part));z=np.flatnonzero((lab==cls)&(half!=part))
            for kind in [0,1]:
                cols=np.flatnonzero((gl.numpy()==cls)&((np.isin(np.arange(len(gl)),orig)==False) if kind else True))
                allowed=orig[i,None]!=cols;weights=(orig[z,None]!=cols)/cnt[orig[z],None]
                freq=(x[:,z][:,:,cols]*weights).sum(1)/weights.sum(0)
                a,b=x[:,i][:,:,cols];events=np.stack([b&~a,a&~b],1)
                out[i,kind,:,0]=events.sum(2)
                for j,score0 in enumerate([freq[0],freq[1]-freq[0],freq[1]],1):
                    score1=np.where(allowed,score0.round(12),-np.inf);size=allowed.sum(1)/10
                    cut=np.sort(score1,axis=1)[np.arange(len(i)),-np.ceil(size).astype(int),None]
                    upper=score1>cut;equal=score1==cut
                    frac=(size-upper.sum(1))/equal.sum(1)
                    chosen=upper+frac[:,None]*equal
                    assert np.allclose(chosen.sum(1),size) and (chosen<=1).all()
                    out[i,kind,:,j]=(events*chosen[:,None]).sum(2)
    print(out.mean(0))
    np.savez_compressed(io.OUT/'route_pop.npz',x=out,cache=hashes,err=err,code=io.sha(__file__),ref=io.sha(io.OUT/'route_race.npz'))
if __name__=='__main__':run()
