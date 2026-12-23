"""Exact first order link ablation. Query-independent and gallery-independent representations."""
from pathlib import Path
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm,role_angular as ang,role_secant as se

def linear(x,t,p):
    val=100*(x@t.T)
    return (1+val-(val@p)[:,None])*(p*p.min()).sqrt()

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    assert io.sha(ck)==r['ck'];q,g=io.paths();X=ang.extract(ck,q,c['q'])[1:];Y=ang.extract(ck,g,c['g'])[1:]
    rows=[];errs=[];mins=[]
    for i in range(2):
        def emb(x,t,m):return rm.embed(x,t,mu,False) if m else torch.cat([linear(u,t,mu) for u in x.split(128)])
        p=mu.double();p=p/p.sum()
        def test(x,t,m):
            y=100*(x[:32].double()@t.double().T)
            return (y+p.log()).softmax(-1)/p if m else 1+y-(y@p)[:,None]
        for a in range(2):
            A=emb(X[i],T[0],a)
            for b in range(2):
                B=emb(Y[i],T[1],b)
                S=torch.cat([(u@B.T).cpu() for u in A.split(64)])
                target=(test(X[i],T[0],a)*p)@test(Y[i],T[1],b).T*p.min()
                errs.append((S[:32,:32].cuda()-target).abs().max().item());mins.append([S.min().item(),S.max().item()])
                assert S.isfinite().all() and S.min()>-1 and S.max()<=1
                rows.append(se.assess(S,str(i)+str(a)+str(b)));del B,S
            del A
    np.savez_compressed(io.OUT/'role_link.npz',a=np.stack(rows).reshape(2,2,2,2,25,3),err=np.asarray(errs),ranges=np.asarray(mins),code=io.sha(__file__),ck=io.sha(ck),rm=io.sha(rm.__file__),sec=io.sha(se.__file__),ang=io.sha(ang.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
