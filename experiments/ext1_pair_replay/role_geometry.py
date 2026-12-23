"""Post-hoc class and source geometry across the frozen final block."""
from pathlib import Path
from .radial import io,torch as t,np
from . import native_ties as nt,refine_measure as rm,role_angular as ang

def summarize(Q,P,y,g,s):
    # All images remain for class centroids. Only source statistics use paired IDs.
    cq=[];cp=[];src=[]
    for j in range(25):
        i=t.where(y==j)[0];k=s[i];assert len(k.unique())==100
        a=Q[i].double();b=P[k].double()
        cq.append(a.mean(0));cp.append(P[g==j].double().mean(0))
        a-=cq[-1];b-=b.mean(0)
        src.append(t.stack([(a*a).sum(),(b*b).sum(),(a*b).sum()])/len(i))
        del a,b
    X=t.stack(cq+cp)
    return (X@X.T).cpu().numpy(),t.stack(src).cpu().numpy()

@t.inference_mode()
def run():
    io.setup();t.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    assert io.sha(ck)==r['ck'];q,p=io.paths()
    A=ang.extract(ck,q,c['q']);B=ang.extract(ck,p,c['g'])
    def enc(x,j,m):
        if m==0:return x
        if m==2:return rm.embed(x,T[j],mu,False)
        h=100*(x@T[j].T);prob=mu/mu.sum()
        h.sub_((h@prob)[:,None]);h.mul_(prob.sqrt());return h
    g=t.from_numpy(r['g']).long().cuda();s=t.from_numpy(r['s']).long().cuda();y=g[s]
    assert (len(y),len(g))==(14179,17100)
    grams=[];mom=[]
    for i,(x,w) in enumerate(zip(A,B)):
        for m in range(3):
            Q=enc(x,0,m);P=enc(w,1,m)
            gram,f=summarize(Q,P,y,g,s);grams.append(gram);mom.append(f)
            del Q,P
            print(i,m,f.mean(0),flush=True)
    np.savez_compressed(io.OUT/'role_geometry.npz',gram=grams,mom=mom,n=y.bincount().cpu().numpy(),
        ck=io.sha(ck),code=io.sha(__file__),rm=io.sha(rm.__file__),ang=io.sha(ang.__file__),
        ref=io.sha(io.OUT/'native_support.npz'),gpu=t.cuda.get_device_name())
if __name__=='__main__':run()
