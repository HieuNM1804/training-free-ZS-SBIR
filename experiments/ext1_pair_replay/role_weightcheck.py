"""Measure source weighting and rounding separately without changing z or evaluator."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm,role_preference as pr

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    v=torch.cat([b.cpu() for b in pr.scores('z',c,T,mu)])
    g=torch.from_numpy(r['g']).long();s=torch.from_numpy(r['s']).long();y=g[s]
    ids,rev,n=s.unique(return_inverse=True,return_counts=True);assert len(ids)==2500
    rows=[]
    for k in range(25):
        loc=(g[ids]==k).nonzero().flatten();idx=ids[loc];assert len(idx)==100
        u=torch.searchsorted(loc,rev[y==k].contiguous());t=v[y==k][:,idx];w=1/n[rev[y==k]].double()
        assert (idx[u]==s[y==k]).all();ans=[];flags=[]
        for x in (t,(1+t)*.5):
            sign=(x.gather(1,u[:,None])-x).sign();flags.append(sign)
            a=(sign.double().sum(1)/99+1)/2
            p=torch.zeros(100,100,dtype=torch.double);p.index_add_(0,u,w[:,None]*(sign.double()+1)/2)
            i,j=torch.triu_indices(100,100,1);l=p[i,j];h=p[j,i]
            both=(l*h).mean();agree=(l+h-2*l*h).mean();bad=((1-l)*(1-h)).mean()
            assert abs(both+agree/2-w@a/100)<1e-10
            ans.extend([a.mean(),w@a/100,((sign==0).sum(1).double()-1).mean()/99,both,agree,bad])
        rows.append([len(t),*ans,(flags[0]!=flags[1]).sum()])
    np.savez_compressed(io.OUT/'role_weightcheck.npz',x=np.asarray(rows,dtype=np.float64),code=io.sha(__file__),pr=io.sha(pr.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
