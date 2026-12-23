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
        w=t.stack([(h+z).exp() for h in (m*0,m) for z in (d*0,d)])
        values=[]
        for l in range(0,len(y),64):
            sl=slice(l,l+64);v=(u[sl]@v_gallery.T).double();pos=y[sl,None]==g
            scores=[]
            for a,b in [(0,1),(2,3)]:
                for up,un in [(a,a),(b,a),(a,b),(b,b)]:
                    score=v*t.where(pos,w[up],w[un]);order=score.argsort(-1,descending=True)
                    ok=g[order]==y[sl,None];ap=((ok.cumsum(-1)/den)*ok).sum(1)/ok.sum(1)
                    scores.append(ap)
            values.append(t.stack(scores))
        out=t.cat(values,1);assert out.isfinite().all();rows.append(out.cpu().numpy());print(nonlin,out.mean(1).tolist(),flush=True)
    np.savez_compressed(io.OUT/'role_normsign.npz',a=rows,length=L,code=io.sha(__file__),gpu=t.cuda.get_device_name(),ck=r['ck'],ref=io.sha(io.OUT/'native_support.npz'),se=io.sha(se.__file__),rm=io.sha(rm.__file__))
if __name__=='__main__':run()
