"""Post-hoc diagnostic of class and within-class log L2 effects, never used in retrieval."""
from . import native_ties as nt,role_secant as se,refine_measure as rm
from .radial import io,torch as t,np,normalize
@t.inference_mode()
def run():
    io.setup();t.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c);rows=[];L=[]
    for nonlin in [True,False]:
        def emb(x,i):
            if nonlin:return rm.embed(x,T[i],mu,False)
            return t.cat([((b@(T[i]-mu@T[i]).T)*mu.sqrt()) for b in x.split(512)])
        u=emb(c['q'].cuda(),0);v=emb(c['g'].cuda(),1)
        L.append(v.norm(dim=1).cpu().numpy())
        u=normalize(u);v=normalize(v)
        # Class labels enter only after extraction. Intermediate states are diagnostic only.
        g=t.from_numpy(r['g']).long().cuda();loga=t.tensor(L[-1],device='cuda',dtype=t.float64).log()
        m=t.stack([loga[g==i].mean() for i in range(25)])[g];d=loga-m
        v_gallery=v
        y=g[t.from_numpy(r['s']).long().cuda()];den=t.arange(1,len(g)+1,device='cuda',dtype=t.double)
        # Each permutation uses a single random cycle per class, shared across all queries.
        ix=[]
        for seed in range(42,50):
            rng=np.random.default_rng(seed);I=np.empty(len(g),int)
            for k in range(25):
                jj=rng.permutation(np.flatnonzero(r['g']==k));I[jj]=np.roll(jj,1)
            assert (I!=np.arange(len(g))).all() and (r['g'][I]==r['g']).all()
            ix.append(I)
        ix=np.stack(ix);w=loga.exp();weights=t.cat([w[None],m.exp()[None],w[ix]])
        values=[]
        for l in range(0,len(y),64):
            sl=slice(l,l+64);sim=(u[sl]@v_gallery.T).double();pos=y[sl,None]==g
            def ap(up,un):
                order=(sim*t.where(pos,weights[up],weights[un])).argsort(-1,descending=True)
                ok=g[order]==y[sl,None];return ((ok.cumsum(-1)/den)*ok).sum(1)/ok.sum(1)
            scores=[ap(0,0)]
            for j in range(1,len(weights)):scores.extend([ap(j,j),ap(0,j),ap(j,0)])
            values.append(t.stack(scores))
        out=t.cat(values,1);assert out.isfinite().all()
        rows.append(t.stack([out[:,y==k].sum(1) for k in range(25)],1).cpu().numpy());print(nonlin,out.mean(1).tolist()[:4],flush=True)
    np.savez_compressed(io.OUT/'role_normperm.npz',a=rows,ix=ix,length=L,code=io.sha(__file__),gpu=t.cuda.get_device_name(),ck=r['ck'],ref=io.sha(io.OUT/'native_support.npz'),se=io.sha(se.__file__),rm=io.sha(rm.__file__))
if __name__=='__main__':run()
