"""Only the evaluator sees per-patch retrieval utility and the actual marginal improvement."""
from marginal_encode import remove,tokens,Images,paths
from fp_reflection import patch_ap,ratio_interval
from direct_core import t,np,interval,verified
from direct_ablation import main,earlier,grade,deltas,record
from pathlib import Path
import time

KEYS=('fp','most','least','near')


def verify(j,m,c,p,H,s,n=12):
    _,g,_,q,_=paths('sketchy_'+j)
    def get(fs,i):
        ds=Images([fs[k] for k in i])
        return t.stack([ds[k] for k in range(len(i))]).cuda()
    def calc(iq,ig):
        z,i,_,fp,_=remove(m,get(q,iq))
        h=tokens(m,get(g,ig))[:,0]
        r=t.arange(len(i),device=i.device)
        return t.cat([fp[:,None],z[r[:,None],i]],1)@h.T,i,z
    iq=np.linspace(0,len(q)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    ref=t.stack([s[k][iq] for k in KEYS],1)
    high=ref.argmax(2).flatten().tolist()
    k=len(high)
    alone=[calc([a],[b]) for a,b in zip(iq,ig)]
    a=t.cat([z[0] for z in alone])[:,:,0]
    b,ib,vec=calc(iq,ig)
    d,id_,_=calc(iq[::-1]+iq[:3],high+ig[::-1]+ig)
    e,ie,_=calc(iq,high+ig)
    f,if_,_=calc(iq[::-1]+iq,ig)
    assert all(t.equal(w,ib) for w in (p[iq],t.cat([z[1] for z in alone]),id_[:n].flip(0),ie,if_[n:]))
    errs=[a-b.diagonal(dim1=0,dim2=2).T,b-ref[:,:,ig],b-d[:n,:,k:k+n].flip([0,2]),b-d[:n,:,k+n:].flip(0),
          b[:3]-d[n:,:,k+n:],b-e[:,:,k:],e-ref[:,:,high+ig],b-f[n:],b-f[:n].flip(0)]
    mx=t.stack([z.abs().amax(0) if z.ndim==2 else z.abs().amax((0,2)) for z in errs]).amax(0)
    err=float((vec-c[iq]).abs().max())
    assert max(err,float(mx.max()))<2.e-4
    return dict(max_abs=dict(zip(KEYS,mx.tolist())),pairs=n,tol=2.e-4,all_choices_identical=True,max_49=err,
      higher=(ref.amax(2)>ref[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist())


def summarize(ap,drop,fp,weights,cos,y):
    delta=fp[:,None]-drop
    delta[abs(delta)<1.e-8]=0.
    def ci(x):return interval(x,y)
    def rates(a,d):
        # Share the vote equally if several candidates are tied for best.
        high=a>=a.max(1,keepdims=True)-1.e-8
        wt=high/high.sum(1,keepdims=True)
        return dict(positive=ci(100*(wt*(d>0)).sum(1)),neutral=ci(100*(wt*(d==0)).sum(1)),
              negative=ci(100*(wt*(d<0)).sum(1)),effect=ci((wt*d).sum(1)))
    peak=np.maximum(fp,drop.max(1))
    oracle=dict(ap=ci(peak),gain=ci(peak-fp),improve5=ci(100*(peak-fp>=5)),
                standalone=ci(np.maximum(fp,ap.max(1))-fp))
    out={}
    for k in (49,12):
        ix=np.argsort(-cos,axis=1,kind='stable')[:,:k]
        a,d,w,z=[np.take_along_axis(b,ix,axis=1) for b in (ap,delta,weights,cos)]
        data=dict(positive=ci(100*(d>0).mean(1)),negative=ci(100*(d<0).mean(1)),neutral=ci(100*(d==0).mean(1)),
                  best_single=rates(a,d),largest_weight=rates(w,d),nearest_fp=rates(z,d))
        u,v=np.triu_indices(k,k=1)
        target=d[:,u]-d[:,v]
        def compare(b):
            x=b[:,u]-b[:,v]
            valid=(np.abs(target)>1.e-8)&(np.abs(x)>1.e-8)
            hit=(np.sign(target)==np.sign(x))&valid
            rows=valid.sum(1)>0
            p=100*hit.sum(1)[rows]/valid.sum(1)[rows]
            return dict(n=int(rows.sum()),rate=interval(p,y[rows]))
        for name,vector in [('utility',a),('mass',w),('cos',z),('absolute_effect',np.abs(d))]:
            data[name]=compare(vector)
        hi=d.max(1)
        data['best_in_set']=ci(hi)
        data['worst_in_set']=ci(d.min(1))
        out[str(k)]=data
    return dict(oracle=oracle,subsets=out)


def run(j,m):
    start=time.monotonic()
    files={'marginal'+j+'.npz':'marginal_encode','photo'+j+'.npy':'gallery_fp','ce_tokens'+j+'.npy':'ce_tokens'}
    sha={k:verified((k,v)) for k,v in files.items()}
    enc=earlier(j,sha,'marginal_encode')
    prev=earlier(j,sha,'routing_grade')
    assert sha['marginal'+j+'.npz']==enc['sha']
    z=np.load('marginal'+j+'.npz')
    c=t.tensor(z['h'],device='cuda')
    p=t.tensor(z['sel'],device='cuda')
    H=t.tensor(np.load('photo'+j+'.npy').T.copy(),device='cuda')
    x=t.tensor(np.load('ce_tokens'+j+'.npy'),device='cuda')
    r=t.arange(len(p),device=p.device)
    cos=(x[:,1:]*x[:,:1]).sum(-1)
    s={'fp':x[:,0].contiguous()@H.T}
    s.update({k:c[r,p[:,i]]@H.T for i,k in enumerate(KEYS[1:])})
    ck=verify(j,m,c,p,H,s)
    print(j,'locked',ck,flush=True)
    rows,ranks,metrics,maps,L,Y=grade(j,s)
    assert abs(np.subtract(metrics['fp'],prev['metrics']['fp'])).max()<1.e-7
    y=Y.cpu().numpy()
    contrasts={k:deltas(maps[k]-maps['fp'],y) for k in KEYS[1:]}
    pi=t.tensor(np.random.default_rng(42).permutation(len(H)),device=H.device)
    ap,kd1=patch_ap(j,x,H,L,Y,pi)
    drop,kd2=patch_ap(j,t.cat([x[:,:1],c],1),H,L,Y,pi)
    dif={k:float(abs(drop[r,p[:,i]].cpu().numpy()-maps[k][:,0]).max()) for i,k in enumerate(KEYS[1:])}
    print(j,'audit',dif,flush=True)
    assert max(dif.values())<.001
    diag=summarize(ap.cpu().numpy(),drop.cpu().numpy(),maps['fp'][:,0],z['w'],cos.cpu().numpy(),y)
    print(j,'oracle',diag['oracle'],'ranks',diag['subsets']['49']['utility'],diag['subsets']['12']['utility'],flush=True)
    record('marginal_grade',j,sha,ck,metrics,rows,ranks,L,Y,start,vs_fp=contrasts,diagnostic_only=diag,
           verification_49=[kd1,kd2],max_error=dif,encode_workers=enc['workers'])


if __name__=='__main__':main(run)
