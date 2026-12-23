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
    for tag in ['uu','mm','ma','am','aa']:
        q,p=tag;part=[]
        for i in range(0,len(y),64):
            sl=slice(i,i+64);s=Q[q][sl]@P[p].T
            same=gl.cuda()==y[sl].cuda()[:,None]
            source_top10=(s.argsort(dim=1,descending=True,stable=True)[:,:10]==src[sl].cuda()[:,None]).any(1).float()
            margin=(s*same).sum(1)/same.sum(1)-(s*~same).sum(1)/(~same).sum(1)
            official=score.metrics.evaluate_batch(list(zip(s.cpu(),y[sl],strict=True)),gl,0,100)
            m=torch.column_stack([official,source_top10.cpu(),margin.cpu()])
            part.append(m)
        rows.append(torch.cat(part).numpy());print(tag,rows[-1].mean(0,dtype=float))
    np.savez_compressed(io.OUT/'route_rank.npz',x=np.stack(rows),cache=hashes,err=err,code=io.sha(__file__),ref=io.sha(io.OUT/'route_site.npz'))
if __name__=='__main__':run()
