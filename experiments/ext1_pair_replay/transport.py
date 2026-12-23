"""Diagnostic distribution swaps at fixed late K. Never used to score a method."""
import torch,json,numpy as np
from experiments.ext1_visual_error_audit import capture as io

def parts(x,y,gl):
    same=y[:,None]==gl[None,:];z=x.double();m=same.sum(1,keepdim=True)
    neg=z.masked_fill(same,torch.inf).sort(1).values.contiguous()
    pos=z.masked_fill(~same,-torch.inf).sort(1,descending=True).values[:,:int(m.max())].contiguous()
    n=len(gl)-m
    u=z.masked_fill(same,0).sum(1,keepdim=True)/n
    sd=(((z-u)**2).masked_fill(same,0).sum(1,keepdim=True)/n).sqrt()
    q1,med,q3=[neg.gather(1,(n-1)*j//4) for j in (1,2,3)]
    assert (sd>0).all() and (q3>q1).all()
    return [( (pos-a)/b,(neg-a)/b,n,m,b) for a,b in [(u,sd),(med,q3-q1)]]

def crossed(p,h):
    pos,_,n,m,scale=p;neg=h[1];j=torch.arange(1,pos.size(1)+1,device=pos.device)[None]
    ahead=n-torch.searchsorted(neg,pos);keep=j<=m
    ap=((j.double()/(j+ahead))*keep).sum(1,keepdim=True)/m
    mean=pos.masked_fill(~keep,0).sum(1,keepdim=True)/m
    spread=((pos-mean).square().masked_fill(~keep,0).sum(1,keepdim=True)/m).sqrt()
    return torch.cat([ap,mean,spread,scale,neg.gather(1,n-100)],1)

@torch.inference_mode()
def run():
    io.setup();ref=np.load(io.OUT/'readgate.npz');q,g=[io.META/f'kv-{k}.pt' for k in ('sketch','photo')]
    assert list(ref['cache'])==[io.sha(q),io.sha(g)]
    Q,G=[torch.load(f,map_location='cuda',weights_only=True) for f in (q,g)]
    _,gl,src=io.labels();gl=gl.cuda();y=gl[src.cuda()];rows=[]
    for i in range(0,len(y),64):
        sl=slice(i,i+64);batch=[]
        for a,b in [('10','11'),('11','10'),('11','11')]:
            batch.append(parts(Q[a][sl]@G[b].T,y[sl],gl))
        out=[]
        for old in batch[:2]:
            states=[old,batch[2]]
            out.append(torch.stack([torch.stack([crossed(states[u][k],states[v][k]) for u,v in [(0,0),(1,0),(0,1),(1,1)]]) for k in range(2)]))
        rows.append(torch.stack(out).cpu());
    x=torch.cat(rows,3).numpy();assert np.isfinite(x).all()
    for j,k in enumerate([1,5]):
        print(j,'mean abs diff AP',abs(x[j,0,0,:,0]-ref['x'][k,:,0]).mean(),abs(x[j,0,3,:,0]-ref['x'][3,:,0]).mean())
    np.savez_compressed(io.OUT/'transport.npz',x=x,code=io.sha(__file__),ref=io.sha(io.OUT/'readgate.npz'))
if __name__=='__main__':run()
