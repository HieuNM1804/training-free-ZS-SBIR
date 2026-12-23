"""Ext-1 audit only. No gallery samples used in feature extraction."""
from .radial import io,torch as t,np
from . import native_ties as nt, refine_measure as rm

@t.inference_mode()
def run():
    io.setup();t.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    x,g=[c[k].cuda() for k in ['q','g']]
    U,V=[(100*(v@h.T)).softmax(1) for v,h in zip((x,g),T)]
    Q,G=[rm.embed(v,h,mu,False) for v,h in zip((x,g),T)]
    cg=V[:,:601].double().sum(1);m=32520/601-1;d=1+m*cg
    H=G/G.sum(1,True);L=Q/Q.sum(1,True)
    labels=t.from_numpy(r['g']).long();y=labels[r['s']];N=len(labels);vals=[]
    den=t.arange(1,201,dtype=t.double);rows=[]
    for i in range(0,len(x),64):
        sl=slice(i,i+64);pos=labels==y[sl,None];a=U[sl];S=a@V.T;Z=Q[sl]@G.T
        C=a[:,:601].double()@V[:,:601].double().T
        w=a[:,:601].argmax(1);e=a.gather(1,w[:,None]).double();k=V[:,w].T.double();q=a[:,:601].double().sum(1,True)
        base=S.double();single=e*k;other=C-single
        assert other.min()>-1e-12
        def change(P,M,D):return ((base+m*P)/((1+m*M)*(1+m*D))).float()
        R=[S,change(single,e,k),change(other,q-e,cg-k),Z,change(C,q,cg)]
        out=[]
        for j,score in enumerate(R):
            v=score.cpu();hit=pos.gather(1,((v+1)*.5).topk(200,1).indices)
            h=hit.sum(1);ap=(hit.cumsum(1)*hit/den).sum(1)/h.clamp_min(1)
            o=((v+1)*.5).topk(N,1).indices;hits=pos.gather(1,o)
            full=(hits.cumsum(1)*hits/t.arange(1,N+1,dtype=t.double)).sum(1)/hits.sum(1)
            out.append(t.stack([h,ap,full],1))
        rows.append(t.stack(out))
    np.savez_compressed(io.OUT/'role_priorlead.npz',a=t.cat(rows,1).numpy(),gpu=t.cuda.get_device_name(),code=io.sha(__file__),rm=io.sha(rm.__file__),ref=io.sha(io.OUT/'native_support.npz'))
if __name__=='__main__':run()
