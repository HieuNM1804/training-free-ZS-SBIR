"""One-image patch reference. Diagnostics run only after single-image scores."""
import torch
import numpy as np
from torch.nn.functional import normalize
from .head_pairs import io,freeze
from experiments.ext1_visual_error_audit.mvp import score


def read(val,attn,edge,op):
    flat=(edge==0).float()
    mask=flat/flat.sum(-1,keepdim=True).clamp_min(1)
    ref=(val*mask[:,None,:,None]).sum(2)
    q=freeze.pool(val,attn,op)
    z=freeze.pool(val-ref[:,:,None,:],attn,op)
    b=freeze.linear(ref.flatten(1),op)/q.norm(dim=1,keepdim=True)
    return normalize(z),b,normalize(q)


@torch.inference_mode()
def run():
    io.setup();v,old,op,log=freeze.cached('sketch')
    out=[]
    for l in range(0,len(v),64):
        sl=slice(l,l+64)
        out.append(read(v[sl].cuda(),old['attention'][sl].cuda(),old['edge'][sl].cuda(),op))
    z,b,q=[torch.cat(u) for u in zip(*out)]
    err=max(float((normalize(q-b)-z).abs().max()),float((old['visual'].cuda()-q).abs().max()))
    assert err<1e-5 and z.shape==(14179,512) and torch.allclose(z.norm(dim=1),torch.ones(len(z),device='cuda'))
    g=freeze.source('photo')[0]['visual'].cuda();assert g.shape==(17100,512)
    _,gl,src=io.labels();y=gl[src];res={}
    def evaluate(key,vec):
        rows=[score.evaluate.batched_metrics((vec[l:l+64]@g.T).cpu(),y[l:l+64],gl,0,100) for l in range(0,len(z),64)]
        res[key]=torch.cat(rows).numpy();print(key,res[key].mean(0,dtype=float),flush=True)
    evaluate('flat',z)
    ids,j=src.unique(return_inverse=True);c=gl[ids].cuda();j=j.cuda()
    avg=b.double().new_zeros(len(ids),512);avg.index_add_(0,j,b.double()/j.bincount()[j,None])
    cls=torch.stack([avg[c==k].mean(0) for k in range(25)])
    same=(100*cls[c]-avg)/99
    e=(cls.sum(0)-cls[c]+same)/25
    evaluate('ref',normalize((q-e[j]).float()))
    evaluate('same',normalize((q-same[j]).float()))
    np.savez_compressed(io.OUT/'flat_origin.npz',**res,cache=log['sha256'],code=io.sha(__file__),err=err,
                       gpu=torch.cuda.get_device_name(),frozen=io.sha(freeze.__file__),evaluator=io.sha(score.evaluate.__file__))

if __name__=='__main__':run()
