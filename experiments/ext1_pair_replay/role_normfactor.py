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
        for scale in (loga*0,m,d,loga):
            w=(scale-scale.max()).exp()
            S=t.cat([(b@v.T).double().mul_(w).cpu() for b in u.split(64)])
            assert S.abs().max()<1.0001;rows.append(se.assess(S,str(len(rows))));del S
        del u,v
    np.savez_compressed(io.OUT/'role_normfactor.npz',a=rows,length=L,code=io.sha(__file__),gpu=t.cuda.get_device_name(),ck=r['ck'],ref=io.sha(io.OUT/'native_support.npz'),se=io.sha(se.__file__),rm=io.sha(rm.__file__))
if __name__=='__main__':run()
