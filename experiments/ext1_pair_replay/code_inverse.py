"""Recover a normalized CLIP feature from this project's own semantic code."""
from .radial import io,torch,np,metric,normalize
from . import native_ties as nt,refine_measure as rm,code_pair as cp

def decode(z,T,mu,n):
    # z is the only per-image quantity. All other inputs are fixed text data.
    A=T[:n].double();A=A-A.mean(0)
    gram=A.T@A
    eig=torch.linalg.eigvalsh(gram)
    assert eig.min()>0
    solver=torch.linalg.solve(gram,A.T).T.contiguous()
    recovered=[];projected=[];shift=mu[:n].double().log()*.5
    zeros=int((z[:,:n]<=0).sum());assert zeros==0
    for v in z[:,:n].split(384):
        r=v.double().log()-shift
        r=(r-r.mean(1,keepdim=True))/100
        recovered.append(r@solver)
        if n>601:
            projected.append(normalize(r,dim=1).float())
    return torch.cat(recovered),torch.cat(projected) if projected else None,torch.sqrt(eig).cpu().numpy()

def code(x,T,mu):
    z=rm.embed(x,T,mu,False);err=[];spectrum=[]
    for n in (601,len(mu)):
        v,proj,sv=decode(z,T,mu,n)
        e=(v-x.double()).norm(dim=1)
        err.append(e.cpu().numpy());spectrum.append(sv)
        print('recovery',n,sv[0],sv[-1],e.max().item(),flush=True)
    return normalize(v,dim=1).float(),proj,np.stack(err),np.stack(spectrum)

def evaluate(Q,G,r):
    g=torch.from_numpy(r['g']).long();s=torch.from_numpy(r['s']).long();y=g[s]
    has=torch.bincount(s,minlength=len(g))>0;ids=s.unique()
    assert torch.bincount(g[has]).eq(100).all()
    rows=[];pair=[]
    for l in range(0,len(Q),64):
        sl=slice(l,l+64);w=(Q[sl]@G.T).cpu()
        assert w.min()>=-1.00001 and w.max()<=1.00001
        z=metric.evaluate.batched_metrics(w,y[sl],g,0,100)
        if l%4096==0:
            a=metric.metrics.evaluate_batch(list(zip(w,y[sl],strict=True)),g,0,100)
            torch.testing.assert_close(z,a,atol=1e-6,rtol=0)
        t=((w+1)*.5).clamp(min=torch.finfo(w.dtype).eps,max=1.)
        own=t.gather(1,s[sl,None]);mask=has[None,:]&(y[sl,None]==g)
        mask.scatter_(1,s[sl,None],False)
        win=((own>t)&mask).sum(1);tie=((own==t)&mask).sum(1)
        rows.append(torch.cat([z.double(),torch.stack([win,tie],1).double()],1))
    Gp=G[ids].double()
    for q in Q.split(512):pair.append(q.double()@Gp.T)
    return torch.cat(rows).numpy(),cp.summarize(torch.cat(pair),r)

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    Q=c['q'].cuda();G=c['g'].cuda()
    D,L,qe,qs=code(Q,T[0],mu);E,M,ge,gs=code(G,T[1],mu)
    out={}
    for k,q,g in [('raw',Q,G),('decoded',D,E),('log',L,M)]:
        out[k],out[k+'pair']=evaluate(q,g,r)
        print(k,out[k].mean(0),out[k+'pair'].mean(0),flush=True)
    np.savez_compressed(io.OUT/'code_inverse.npz',**out,qe=qe,ge=ge,qs=qs,gs=gs,
        ref=io.sha(io.OUT/'native_support.npz'),nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),
        pair=io.sha(cp.__file__),ev=io.sha(metric.evaluate.__file__),code=io.sha(__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
