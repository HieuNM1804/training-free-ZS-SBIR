"""One frozen sketch, one frozen photo, two segmentations of exactly the same strings."""
from direct_core import features,post,labels,init,save,t,np,verified,interval
from ranking_depth import measure
from template_retention import report
from template_retention_bank import words
from direct_verify import pixels,replay
from gallery import load
from pathlib import Path
import time,json,hashlib

CHECK=('p376','test','split','shuffle','avg','wrong','photo','both','two')


def diagnostics(j,names,Y,rows,indices):
    tag=Path(__file__).with_name('label_ids_eval.json')
    labels=json.loads(tag.read_bytes())
    mapping={int(k):i for i,k in enumerate(words())}
    lookup=np.array([mapping.get(labels[x],-1) for x in names])
    y=Y.cpu().numpy()
    target=lookup[y]
    ok=target>=0
    ap={k:v[:,int(j)-1].numpy() for k,v in rows.items()}
    high={k:(t.cat(v).numpy()==target[:,None]).any(1)&ok for k,v in indices.items()}
    has=high['p376']
    out={}
    for key,h in high.items():
        d=ap[key]-ap['p376']
        def group(mask):
            return dict(n=int(mask.sum()),change=interval(d*mask,y))
        out[key]=dict(low=group(ok&~has),enters=group(h&~has),leaves=group(~h&has),
                      stays=group(h&has),absent=group(~ok),still_low=group(ok&~has&~h))
    oracle=np.maximum(ap['p376'],ap['split'])
    return dict(words=out,valid_names=int((lookup>=0).sum()),n=int(ok.sum()),label_file=hashlib.sha256(tag.read_bytes()).hexdigest(),
                oracle=float(oracle.mean()),oracle_gain=interval(oracle-ap['p376'],y),
                oracle_vs_two=interval(oracle-ap['two'],y))


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    P=post(B.double(),T)
    file='open'+j+'.npz'
    hashes[file]=verified((file,'open_encode'))
    with np.load(file) as src:
        Z=t.tensor(src['q'][:,0],device=T.device)
        Z[src['mass'][:,0]==0]=Q[src['mass'][:,0]==0]
    file='spelling_text.npz'
    hashes[file]=verified((file,'spelling_bank'))
    with np.load(file) as src:
        S,W=[t.tensor(src[k],device=T.device,dtype=T.dtype) for k in ('split','wrong')]
    J=(T+S)*.5
    N=t.nn.functional.normalize(J)
    sh=t.tensor(np.random.default_rng(42).permutation(len(T)),device=T.device)
    A=(T+W)*.5
    def score(x,y):return post(x[1].double(),J)@post(y[2].double(),T).T
    ck=pixels(j,v,score,lambda idx:post(Q[idx].double(),J)@P.T)
    names,L,Y,pi=labels(j)
    ranks={k:t.empty(len(Q),len(B),dtype=t.float32) for k in CHECK}
    rows={}
    indices={}
    M=post(B.double(),J)
    errors=[]
    for i in range(0,len(Q),320):
        sl=slice(i,i+320)
        x=Q[sl].double()
        q=post(x,T)
        r=post(x,S)
        f=post(x,J)
        check=(q*r).sqrt()
        errors.append((check/check.sum(1,keepdim=True)-f).abs().max())
        d=dict(p376=q,split=r,test=f,avg=(q+r)/2,wrong=post(x,A),unit=post(x,N),
               shuffle=post(x,(T+S[sh])*.5),two=(q+post(Z[sl].double(),T))/2)
        for k,u in d.items():
            ids=u.argsort(dim=1,descending=True,stable=True)[:,:32].cpu()
            indices.setdefault(k,[]).append(ids)
        def grade(k,s):
            a,h=measure(s[:,pi],L,Y[sl],k in ranks)
            rows.setdefault(k,[]).append(a)
            if h is not None:ranks[k][sl]=h
        grade('fp',F[sl]@H.T)
        for k,u in d.items():grade(k,u@P.T)
        grade('photo',q@M.T)
        grade('both',f@M.T)
    ck['geometric']=float(t.stack(errors).max())
    assert ck['geometric']<1e-10
    out=report(j,names,rows,L,Y,ck,hashes)
    rows={k:t.cat(a) for k,a in rows.items()}
    out['posthoc']=diagnostics(j,names,Y,rows,indices)
    print(j,{k:round(a[0],4) for k,a in out['metrics'].items()},out['posthoc']['oracle'])
    out['kd']=replay(j,rows,ranks,L,Y)
    out.update(workers=len(CHECK),seconds=time.monotonic()-start)
    save('spelling_grade',j,out)


if __name__=='__main__':
    init()
    v=load()
    for j in '12':run(j,v)
    print('DONE')
