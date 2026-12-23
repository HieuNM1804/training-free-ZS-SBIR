"""Post-hoc factorial test. Class means are diagnostic only."""
from . import native_ties as nt, refine_measure as rm
from .radial import io,torch as t,np,normalize

@t.inference_mode()
def run():
    io.setup();t.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    u=normalize(rm.embed(c['q'].cuda(),T[0],mu,False));Z=rm.embed(c['g'].cuda(),T[1],mu,False)
    v=normalize(Z);ell=Z.norm(dim=1).double().log();stats=[]
    masks=[np.arange(len(mu))<601];allw=[];errors=[]
    for n,k in [(11,590),(300,16260)]:
        for seed in range(42,48):
            rng=np.random.default_rng(seed);mask=np.zeros(len(mu),bool)
            mask[rng.choice(601,n,False)]=True;mask[601+rng.choice(32520,k,False)]=True;masks.append(mask)
    for mask in masks:
        stats=[];I=t.tensor(mask,device='cuda')
        for z in Z.split(256):
            x=z.double();p=x*(mu/mu.min()).sqrt()
            def C(j):
                m=p[:,j].sum(1).log();return m,x[:,j].square().sum(1).log()-2*m
            a,b=C(I);u2,c=C(~I);stats.append(t.stack([a-u2,b,c]))
        F=t.cat(stats,1);g=t.as_tensor(r['g'],device='cuda').long();y=g[t.as_tensor(r['s'],device='cuda').long()]
        def center(x):return t.stack([x[...,g==k].mean(-1) for k in range(25)],-1)[...,g]
        m=center(ell);means=center(F);scales=[]
        for state in range(8):
            h,l,r2=[(F if state&(1<<j) else means)[j] for j in range(3)]
            z=.5*(t.logaddexp(2*h+l,r2)-2*t.nn.functional.softplus(h))
            scales.append(z-center(z)+m)
        S=t.stack(scales);err=(S[7]-ell).abs().max().item();assert err<1e-5
        S[0]=m;S[7]=ell;allw.append(S.exp());errors.append(err)
    w=t.cat(allw);pairs=[(i,i) for i in range(len(w))]
    den=t.arange(1,len(g)+1,device='cuda',dtype=t.double);rows=[]
    for j in range(0,len(y),64):
        sl=slice(j,j+64);x=(u[sl]@v.T).double();pos=y[sl,None]==g
        def ap(a,b):
            idx=(x*t.where(pos,w[a],w[b])).argsort(-1,descending=True)
            ok=g[idx]==y[sl,None];return ((ok.cumsum(1)/den)*ok).sum(1)/ok.sum(1)
        rows.append(t.stack([ap(a,b) for a,b in pairs]))
    out=t.cat(rows,1);a=t.stack([out[:,y==k].sum(1) for k in range(25)],1)
    np.savez_compressed(io.OUT/'role_normpartition.npz',a=a.cpu().reshape(13,8,25),err=errors,code=io.sha(__file__),rm=io.sha(rm.__file__),ref=io.sha(io.OUT/'native_support.npz'),gpu=t.cuda.get_device_name())
if __name__=='__main__':run()
