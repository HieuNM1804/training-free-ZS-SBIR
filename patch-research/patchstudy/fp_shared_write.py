"""Is a spatially constant write in block 11 detrimental when FP reads all locations?"""
import hashlib,time
from fp_reflect_encode import data,Images,paths,tokens
from direct_core import features,t,np,interval
from shared_rival_limit import reference
from pair_language import shots,grade,earlier,deltas,record,main

KEYS=['remove','value','attention','omit_mlp','shared','center_all']


def encode(m,raw):
    x=m.begin(raw)
    for b in m.L[:10]:
        x=b(x)
    b=m.L[10]
    u=x+b.attention(b.ln_1(x))
    d=b.mlp(b.ln_2(u))
    y=u+d
    mu=d[1:].mean(0,keepdim=True)
    a,v=m.read(y)
    p,w=m.read(u+(d-mu))
    def read(a,v):
        return m.message(m.pool(a,v))
    return t.stack([read(a,v),read(p,w),read(a,w),read(p,v),read(*m.read(u)),
                    read(*m.read(u+mu)),read(*m.read(y-y[1:].mean(0,keepdim=True)))],1)


def verify(j,m,s,n=12):
    _,g,_,q,_=paths('sketchy_'+j)
    def raw(ds,ix):
        a=Images([ds[k] for k in ix])
        return t.stack([a[i] for i in range(len(ix))]).cuda()
    def calc(a,b):
        return encode(m,raw(q,a))@tokens(m,raw(g,b))[:,0].T
    iq=np.linspace(0,len(q)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    ref=t.stack([s[k][iq] for k in ['fp']+KEYS],1)
    high=ref.argmax(2).flatten().tolist()
    k=len(high)
    a=t.stack([calc([i],[h])[0,:,0] for i,h in zip(iq,ig)])
    b=calc(iq,ig)
    c=calc(iq[::-1]+iq[:3],high+ig[::-1]+ig)
    d=calc(iq,high+ig)
    e=calc(iq[::-1]+iq,ig)
    diffs=[a-b.diagonal(dim1=0,dim2=2).T,b-ref[:,:,ig],b-c[:n,:,k:k+n].flip([0,2]),
            b-c[:n,:,k+n:].flip(0),b[:3]-c[n:,:,k+n:],b-d[:,:,k:],d-ref[:,:,high+ig],
            b-e[n:],b-e[:n].flip(0)]
    err=t.stack([z.abs().amax(0) if z.ndim==2 else z.abs().amax((0,2)) for z in diffs]).amax(0)
    assert float(err.max())<2.e-4
    return dict(max_abs=dict(zip(['fp']+KEYS,err.tolist())),pairs=n,tol=2.e-4,
       higher=(ref.amax(2)>ref[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist())


def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    old=earlier(j,sha,'patch_agreement')
    T=T.double()
    scores=reference(f,Q,None,h,B,T)
    check=shots(j,m,reference,scores,T)
    _,_,_,qs,_=paths('sketchy_'+j)
    digest=hashlib.sha256()
    vectors=[]
    for raw in data.threaded_batches(Images(qs),96,10,True):
        digest.update(raw.numpy())
        vectors.append(encode(m,raw.cuda(non_blocking=True)))
    z=t.cat(vectors)
    err=float((z[:,0]-f).abs().max())
    assert len(z)==len(qs) and digest.hexdigest()==old['check']['rgb'] and err<2.e-4
    assert t.isfinite(z).all() and (z.norm(dim=-1)-1).abs().max()<2.e-5
    check.update(max_vector=err,rgb=digest.hexdigest())
    for k,v in zip(KEYS,z[:,1:].unbind(1)):
        scores[k]=v@h.T
    check['pooled']=verify(j,m,scores)
    print(j,check['pooled'],flush=True)
    rows,ranks,metrics,maps,L,Y=grade(j,scores)
    for k in ('fp','p376'):
        assert abs(np.subtract(metrics[k],old['metrics'][k])).max()<1.e-6
    scores.clear()
    y=Y.cpu().numpy()
    fp=maps['fp'][:,0]<50
    p=maps['p376'][:,0]<50
    result={}
    for k,mask in [('all',y>=0),('both_under50',fp&p),('only_fp_under50',fp&~p),('only_p376_under50',~fp&p)]:
        a={name:v[mask,0] for name,v in maps.items()}
        ci=lambda x:interval(x,y[mask])
        result[k]=dict(n=int(mask.sum()),ap={name:float(v.mean()) for name,v in a.items()},
            oracle_gain=ci(np.maximum(a['remove']-a['fp'],0.)),
            marginal_attention=ci((a['remove']-a['value']+a['attention']-a['fp'])/2),
            marginal_value=ci((a['remove']-a['attention']+a['value']-a['fp'])/2),
            interaction=ci(a['remove']+a['fp']-a['attention']-a['value']))
    print(j,'effects',result['all'],flush=True)
    record('fp_shared_write',j,sha,check,metrics,rows,ranks,L,Y,start,diagnostic_only=result,
           vs_fp={k:deltas(v-maps['fp'],y) for k,v in maps.items() if k!='fp'},
           vs_control={k:deltas(maps['remove']-v,y) for k,v in maps.items() if k!='remove'},
           loader_workers=10,bootstrap_by_class=10000)


if __name__=='__main__':main(run)
