"""Certificate for independent name consideration. Diagnostics on fixed ranks only."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm,event_pair as ep

C=601/32520
def certificate(Z,mu):
    size=torch.arange(1,32521,device=Z.device,dtype=torch.double)
    mass=-torch.expm1(size*np.log1p(-C))
    out=[]
    for z in Z.split(128):
        a=z.double()*mu.double().sqrt()
        p=a[:,601:]/a.sum(1,keepdim=True)
        e=p.sort(1,descending=True).values
        v,k=(e.cumsum(1)-mass).max(1)
        u=(e-C).clamp_min(0).sum(1)
        assert (v.clamp_min(0)+1e-12>=u).all()
        out.append(torch.stack([p.sum(1),e[:,0],u,v.clamp_min(0),torch.where(v>0,k+1,0)],1))
    return torch.cat(out)

def available(z,mu):
    # Compute the retained part of E in double precision.
    p=z*mu.double().sqrt()
    h=p[:,601:]/p.sum(1,keepdim=True)
    return z[:,601:]*(C/h).clamp_max(1)

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3)
    r,c=nt.cached();T,m=rm.bank(c)
    Q=rm.embed(c['q'].cuda(),T[0],m,False)
    G=rm.embed(c['g'].cuda(),T[1],m,False)
    qs=certificate(Q,m).cpu().numpy();gs=certificate(G,m).cpu().numpy()
    print(qs.mean(0),gs.mean(0),flush=True)
    G=G.double()
    keep=torch.empty_like(G[:,601:],memory_format=torch.contiguous_format)
    for i in range(0,len(G),128):
        keep[i:i+128]=available(G[i:i+128],m)
    g=torch.from_numpy(r['g']).long().cuda();s=torch.from_numpy(r['s']).long().cuda()
    y=g[s];has=torch.bincount(s,minlength=len(g))>0
    src=torch.stack([torch.where(has&(g==j))[0] for j in range(25)])
    assert src.shape==(25,100)
    rows=[];err=0.
    for i in range(0,len(Q),128):
        sl=slice(i,i+128)
        q=Q[sl].double();K=q@G.T
        E=q[:,601:]@G[:,601:].T
        W=available(q,m)@keep.T
        err=max(err,float(((E+q[:,:601]@G[:,:601].T)/K-1).abs().max()))
        assert (E>0).all() and (W/E).max()<1+1.e-10
        cols=[(E-W)/K,(E-W)/E,E/K]
        z=K.log();ok=y[sl,None]==g
        ids=src[y[sl]];m0=ids==s[sl,None]
        def check(a,b,t):
            x=ep.bracket(a,b[:2],~t,t)
            u=ep.bracket(a,[b[2],torch.zeros_like(a)],~t,t)
            return torch.cat([x[:,:8],u[:,4:6]],1)
        cat=check(z,cols,ok)
        source=check(z.gather(1,ids),[v.gather(1,ids) for v in cols],m0)
        rows.append(torch.stack([cat,source],1).cpu())
        if i%2048==0:print(i,err,flush=True)
    x=torch.cat(rows).numpy()
    print(x.mean(0),flush=True)
    np.savez_compressed(io.OUT/'choice_bound.npz',x=x,q=qs,g=gs,c=C,err=err,
        ref=io.sha(io.OUT/'native_support.npz'),code=io.sha(__file__),nt=io.sha(nt.__file__),
        rm=io.sha(rm.__file__),ep=io.sha(ep.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
