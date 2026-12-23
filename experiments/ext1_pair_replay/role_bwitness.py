"""One dictionary, two existing prompts, no positives along the diagonal."""
from .role_bcycleword import encode,io,t,np,nt,pv,metric,os
from . import role_bcycleword as base

def agreement(T):
    parts=[]
    for i in range(0,T.size(1),256):
        probs=[]
        for x in T:
            logit=100*(x[i:i+256]@x.T)
            logit.diagonal(offset=i).fill_(-t.inf)
            probs.append(logit.double().softmax(1))
        a,b=probs
        parts.append(t.stack([(a*b).sum(1),a.norm(dim=1)*b.norm(dim=1)]))
    return t.cat(parts,1)

@t.inference_mode()
def run(k):
    io.setup();t.set_num_threads(2);r,c=nt.cached();key='W' if k=='B' else 'N'
    T=c[key].cuda();a,b=agreement(T);assert (a>0).all() and (b>=a-1e-12).all()
    order=np.random.default_rng(42).permutation(len(a));lab=t.from_numpy(r['g']);y=lab[r['s']]
    D=dict(a=a.cpu().numpy(),b=b.cpu().numpy(),order=order)
    for h in ('BW' if k=='B' else 'N'):
        m=pv.rebuild(*c['W']) if h=='B' else None
        for j,w in enumerate([None,a,b,a[order]]):
            Q,dq=encode(c['q'].cuda(),T[0],w,m,0);G,dg=encode(c['g'].cuda(),T[1],w,m,1)
            if m and w is None:Q=pv.query(m,c['q'].cuda(),601,30.)
            out=[]
            for i in range(0,len(y),64):
                sl=slice(i,i+64);s=(Q[sl]@G.T).cpu()
                out.append(t.cat([metric.evaluate.batched_metrics(s,y[sl],lab,u,v) for u,v in [(0,100),(200,200)]],1))
            tag=h+str(j);D[tag]=t.cat(out).numpy();D[tag+'tv']=[dq.mean(),0 if dg is None else dg.mean()]
            print(tag,D[tag].astype(float).mean(0),flush=True);del Q,G
    np.savez_compressed(io.OUT/('role_'+k.lower()+'witness.npz'),code=io.sha(__file__),body=io.sha(base.__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),ev=io.sha(metric.evaluate.__file__),ck=io.visual.CHECKPOINT_SHA,**D)
if __name__=='__main__':run('B')
