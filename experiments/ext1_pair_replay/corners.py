"""Exact partition of query AP loss by wrong class, for diagnosis only."""
import torch,numpy as np
from experiments.ext1_visual_error_audit import capture as io

def count(scores,y,gl):
    order=scores.argsort(dim=1,descending=True,stable=True);lab=gl[order]
    same=lab==y[:,None];weight=same.double()/torch.arange(1,len(gl)+1,device=gl.device)
    value=weight.flip(1).cumsum(1).flip(1)*(~same)/same.sum(1,keepdim=True)
    loss=value.new_zeros(len(y),25).scatter_add_(1,lab,value)
    ap=(weight*same.cumsum(1)).sum(1)/same.sum(1)
    assert (loss.sum(1)+ap-1).abs().max()<1e-10
    inversions=(same.sum(1,keepdim=True)-same.cumsum(1))*(~same)
    pairs=loss.new_zeros(len(y),25).scatter_add_(1,lab,inversions.double())
    pairs=pairs/(same.sum(1,keepdim=True)*(~same).sum(1,keepdim=True))
    return torch.stack([loss,pairs],-1)

@torch.inference_mode()
def run():
    io.setup();ref=np.load(io.OUT/'readgate.npz');q,g=[io.META/f'kv-{k}.pt' for k in ('sketch','photo')]
    assert list(ref['cache'])==[io.sha(q),io.sha(g)]
    Q,G=[torch.load(f,map_location='cuda',weights_only=True) for f in (q,g)]
    _,gl,src=io.labels();gl=gl.cuda();y=gl[src.cuda()];rows=[]
    for i in range(0,len(y),64):
        sl=slice(i,i+64)
        rows.append(torch.stack([count(Q[a][sl]@G[b].T,y[sl],gl) for a,b in [('10','11'),('11','10'),('11','11'),('10','10')]]).cpu())
    x=torch.cat(rows,1).numpy();err=abs(1-x[:3,:,:,0].sum(2)-ref['x'][[1,5,3],:,0]);print(err.mean(1),err.max(1))
    assert np.isfinite(x).all() and err.mean(1).max()<1e-6
    np.savez_compressed(io.OUT/'corners.npz',x=x,code=io.sha(__file__),ref=io.sha(io.OUT/'readgate.npz'))
if __name__=='__main__':run()
