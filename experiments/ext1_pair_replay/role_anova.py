"""Ext1 only. Orthogonal projections of the rank error tensor, without changing scores."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm,role_preference as pref

def energy(h):
    p,n=h.shape[-2:];a=h.sum(-1);b=h.sum(-2)
    v=a.sum(-1).square().sum()/(p*n);u=a.square().sum()/n;w=b.square().sum()/p
    return torch.stack([v,w-v,u-v,h.square().sum()-w-u+v]).reshape(2,2)

def decompose(R,S,ok):
    p=R[:,ok].double();n=R[:,~ok];v=p.rsqrt();count=len(R)
    parts=p.new_zeros(2,2,2);total=p.new_zeros(p.size(1),n.size(1))
    for src in S.unique():
        I=(S==src).nonzero().flatten()
        h=(n[I,None,:]<p[I,:,None])*v[I,:,None]
        m=h.mean(0);parts[0]+=len(I)*energy(m);parts[1]+=energy(h);total+=h.sum(0)
        del h
    c=energy(total)/count
    return torch.stack([c,parts[0]-c,parts[1]-parts[0]])/p.size(1)

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    g=torch.from_numpy(r['g']).long();s=torch.from_numpy(r['s']).long();y=g[s];out=[];errors=[]
    path=io.META/'role_anova_ref.npz';assert io.sha(path)=='38bdb77e49be3bdb017030e085bdce78f358e59ba6ee32d4e4e187e854a20b35'
    for tag,ap_ref in zip(['z','B1','R'],np.load(path)['ap'],strict=True):
        ref=ap_ref[:,None]
        ranks=[]
        for f in pref.scores(tag,c,T,mu):
            w=((1+f.cpu())*.5).clamp(torch.finfo(f.dtype).eps,1.)
            ids=w.topk(len(g),sorted=True).indices
            ranks.append(torch.empty_like(ids).scatter_(1,ids,torch.arange(1,len(g)+1).expand_as(ids)).short())
        a=torch.cat(ranks);del ranks
        rows=[];mx=0.;print(tag,'ranks',flush=True)
        for k in range(25):
            I=y==k;ok=(g==k).cuda();A=a[I].cuda();b=decompose(A,s[I].cuda(),ok)
            p=A[:,ok].double().sort(1).values
            loss=1-(torch.arange(1,p.size(1)+1,device=p.device)/p).mean(1)
            assert abs(loss.sum()-b.sum())<1.e-7 and b.min()>-1.e-8
            delta=(1.-loss.cpu()-torch.from_numpy(ref[I.numpy(),0]).double()).abs().max().item()
            assert delta<1.e-6,delta
            mx=max(mx,delta);rows.append(b.cpu().numpy())
            if k%5==0:print(tag,k,mx,flush=True)
        out.append(np.stack(rows));errors.append(mx);print(tag,np.sum(out[-1],axis=0)*100/len(y),flush=True)
    np.savez_compressed(io.OUT/'role_anova.npz',x=np.stack(out),errors=errors,n=y.bincount().numpy(),code=io.sha(__file__),pref=io.sha(pref.__file__),rm=io.sha(rm.__file__),nt=io.sha(nt.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
