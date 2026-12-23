"""Split R between value and priority under coordinate or one-to-one content matching."""
from itertools import product
import torch,numpy as np
from torch.nn.functional import normalize
from scipy.optimize import linear_sum_assignment
from .head_pairs import io,freeze
from experiments.ext1_visual_error_audit.mvp import score

@torch.inference_mode()
def run():
    io.setup();f=io.OUT/'redraw_sort.npz';ix=np.load(f)['ix']
    v,o,op,meta=freeze.cached('sketch');G=freeze.source('photo')[0]['visual'].cuda()
    _,gl,src=io.labels();y=gl[src];out=[];dist=[];torch.set_num_threads(3)
    for j in range(0,len(ix),64):
        t=ix[j:j+64].T.copy();att=o['attention'][t].cuda();val=v[t].cuda()
        a,k=att.sort(dim=-1,descending=True,stable=True)
        u=val.mean(3,True);r=val-u;h=r.transpose(2,3).flatten(3).double()
        cost=torch.cdist(h[0],h[1]).square().cpu().numpy()
        pi=np.stack([linear_sum_assignment(c)[1] for c in cost]);ii=np.arange(49)
        assert (np.sort(pi)==ii).all()
        dist.append(np.stack([cost[:,ii,ii].sum(1),cost[np.arange(len(pi))[:,None],ii,pi].sum(1)],1))
        maps=torch.from_numpy(np.stack([pi,pi.argsort(1)])).cuda()
        rows=[]
        for match,donor in product(range(2),repeat=2):
            other=1-donor
            loc=k[other]
            if match:loc=maps[other,:,None,:].expand_as(loc).gather(2,loc)
            val_rank=r[donor].gather(2,loc[...,None].expand_as(r[donor]))
            for i,l in product(range(2),repeat=2):
                raw=u[i].squeeze(2)+(a[l,...,None]*val_rank).sum(2)
                q=normalize(freeze.linear(raw.flatten(1),op))
                rows.append(score.evaluate.batched_metrics((q@G.T).cpu(),y[t[0]],gl,0,100)[:,0])
        out.append(torch.stack(rows,1).view(len(t[0]),2,2,4))
        if j%2048==0:print(j,flush=True)
    ap=torch.cat(out).numpy();print(ap.mean(0,dtype=float)*100,flush=True)
    np.savez_compressed(io.OUT/'redraw_match.npz',ap=ap,cost=np.concatenate(dist),code=io.sha(__file__),ref=io.sha(f),cache=meta['sha256'],evaluator=io.sha(score.evaluate.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
