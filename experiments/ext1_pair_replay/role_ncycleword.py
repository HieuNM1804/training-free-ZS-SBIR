"""Dual-softmax reliability of one frozen bank in two contexts."""
from pathlib import Path
import os
from .role_b1inverse import source,io,t,np,nt,pv,metric,normalize

def cycle(T):
    def diag(U,V):
        out=[]
        for i in range(0,len(U),512):
            logits=100*(U[i:i+512]@V.T)
            out.append(logits.double().log_softmax(1).diagonal(offset=i).clone())
        return t.cat(out)
    D,F=T
    return (diag(D,F)+diag(F,D)).exp()

def encode(x,T,w,m,side):
    if m and side:return x,None
    out=[];tv=[]
    for b in x.split(128 if m else 512):
        L=source(m,b) if m else 100*(b@T.T)
        p=L.softmax(1);q=p
        if w is not None:
            q=p*w.to(p);q=q/q.sum(1,True)
        tv.append(.5*(q-p).abs().sum(1))
        out.append(normalize(q@m.output_atoms,dim=1).float() if m else q)
    return t.cat(out),t.cat(tv).cpu().numpy()

@t.inference_mode()
def run():
    io.setup();t.set_num_threads(2);r,c=nt.cached();tag=Path(__file__).stem
    small=tag=='role_bcycleword';key='W' if small else 'N'
    T=c[key].cuda();w=cycle(T);assert w.min()>0 and w.max()<=1
    order=np.random.default_rng(42).permutation(len(w));base=pv.rebuild(*c['W']) if small else None
    g=t.from_numpy(r['g']);y=g[r['s']];save={}
    for code in ('BW' if small else 'N'):
        m=base if code=='B' else None
        for j,h in enumerate([None,w,w[order]]):
            Q,dq=encode(c['q'].cuda(),T[0],h,m,0);G,dg=encode(c['g'].cuda(),T[1],h,m,1)
            if m and h is None:Q=pv.query(m,c['q'].cuda(),601,30.)
            out=[]
            for i in range(0,len(y),64):
                sl=slice(i,i+64);s=(Q[sl]@G.T).cpu()
                out.append(t.cat([metric.evaluate.batched_metrics(s,y[sl],g,a,b) for a,b in [(0,100),(200,200)]],1))
            name=code+str(j);x=t.cat(out);save[name]=x.numpy();print(name,x.double().mean(0),flush=True)
            for k,values in [('q',dq),('g',dg)]:
                if values is not None:save[name+k]=values
            del Q,G
    np.savez_compressed(io.OUT/(tag+'.npz'),w=w.cpu().numpy(),order=order,code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),ev=io.sha(metric.evaluate.__file__),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),ck=io.visual.CHECKPOINT_SHA,pv=io.sha(pv.__file__),**save)
if __name__=='__main__':run()
