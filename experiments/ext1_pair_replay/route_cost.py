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
    groups=np.zeros((2,len(gl),2,4));cnt=np.bincount(orig)
    for cls in range(25):
        for part in [0,1]:
            z=np.flatnonzero((lab==cls)&(half!=part))
            for kind in [0,1]:
                cols=np.flatnonzero((gl.numpy()==cls)&(~np.isin(np.arange(len(gl)),orig) if kind else True))
                weights=(orig[z,None]!=cols)/cnt[orig[z],None]
                a,b=(x[:,z][:,:,cols]*weights).sum(1)/weights.sum(0)
                groups[part,cols,kind,0]=1
                for j,val in enumerate((b-a,a-b,a),1):
                    v=val.round(12);size=len(v)/10;cut=np.sort(v)[-int(np.ceil(size))]
                    groups[part,cols,kind,j]=(v>cut)+(v==cut)*((size-(v>cut).sum())/(v==cut).sum())
    assert np.allclose(groups[:,:,:,1:].sum(1)*10,groups[:,:,:,0:1].sum(1))
    m=torch.as_tensor(groups,device='cuda');h=torch.as_tensor(half,device='cuda').long();rows=[]
    for q in ['m','a']:
        out=[]
        for i in range(0,len(y),64):
            sl=slice(i,i+64);s=(Q[q][sl]@P[q].T).cpu();s=((s+1)*.5).clamp(min=torch.finfo(s.dtype).eps,max=1.)
            order=s.topk(len(gl),dim=1).indices.cuda();pos=(L[order]==y[sl,None].cuda()).double()
            z=pos/(pos.sum(1,True)*torch.arange(1,len(gl)+1,device='cuda'))
            c=z*(1-pos).cumsum(1);r=(1-pos)*z.flip(1).cumsum(1).flip(1)
            out.append((torch.stack([c,r],1)@m[h[sl,None],order].flatten(2)).cpu())
        rows.append(torch.cat(out).numpy())
    vals=np.stack(rows).reshape(2,len(y),2,2,4)
    print(vals.mean(1))
    np.savez_compressed(io.OUT/'route_cost.npz',x=vals,cache=hashes,err=err,code=io.sha(__file__),ref=io.sha(io.OUT/'route_pop.npz'))
if __name__=='__main__':run()
