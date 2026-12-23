"""Full factorial transport between two original drawings. Diagnostics, never a query model."""
from itertools import product
import torch,numpy as np
from torch.nn.functional import normalize
from .head_pairs import io,freeze
from experiments.ext1_visual_error_audit.mvp import score

def pairs(z):
    gl,gw,src,y,w=[z[k] for k in ('gl','gt','src','y','qt')]
    tab=np.zeros((25,601),int);np.add.at(tab,(gl,gw),1);ok=tab[y,w]>0
    def choices(k):
        l=np.flatnonzero(src==k);return product(l[~ok[l]],l[ok[l]])
    return np.array([ij for k in np.unique(src) for ij in choices(k)])

@torch.inference_mode()
def run():
    io.setup();f=io.OUT/'word_collision.npz';z=np.load(f);ix=pairs(z)
    v,o,op,meta=freeze.cached('sketch');G=freeze.source('photo')[0]['visual'].cuda()
    _,gl,src=io.labels();y=gl[src];np.testing.assert_array_equal(z['src'],src.numpy())
    assert len(np.unique(src[ix[:,0]]))==1501
    out=[];err=0.;print('pairs',len(ix),flush=True)
    for j in range(0,len(ix),64):
        t=ix[j:j+64].T.copy();att=o['attention'][t].cuda();val=v[t].cuda()
        a,k=att.sort(dim=-1,descending=True,stable=True)
        u=val.mean(3,True);r=(val-u).gather(3,k[...,None].expand_as(val))
        def intervene(i,h,l):
            raw=u[i].squeeze(2)+(a[l,...,None]*r[h]).sum(2)
            return normalize(freeze.linear(raw.flatten(1),op))
        rows=[]
        for i,h,l in product(range(2),repeat=3):
            q=intervene(i,h,l)
            if i==h==l:err=max(err,float((q.cpu()-o['visual'][t[i]]).abs().max()))
            rows.append(score.evaluate.batched_metrics((q@G.T).cpu(),y[t[0]],gl,0,100))
        out.append(torch.stack(rows,1));
        if j%2048==0:print(j,err,flush=True)
    assert err<1e-5
    ap=torch.cat(out).numpy();print(ap.mean(0,dtype=float)*100,flush=True)
    np.savez_compressed(io.OUT/'redraw_sort.npz',ap=ap,ix=ix,blank=(o['edge']==0).sum(1).numpy(),err=err,code=io.sha(__file__),ref=io.sha(f),cache=meta['sha256'],evaluator=io.sha(score.evaluate.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
