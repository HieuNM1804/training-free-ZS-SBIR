"""Factorial public vocabulary study. No empirical word frequencies."""
from lexical_variants import objects,IDBITS,base64,json,Path,hashlib
from direct_core import features,labels,post,evaluate,init,save,t,np,interval,independent
from second_order import compare
from scipy.stats import hypergeom


def masks(W):
    raw=json.loads(Path('things_ids.json').read_bytes())
    b=Path('things_split.json').read_bytes()
    sha=hashlib.sha256(b).hexdigest()
    assert sha=='9a2bc9c1f3a25867739b9e547ed3e2d5b2b56f0860f7b67125a83042d2f780e8'
    flags=json.loads(b)
    vocab=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode(IDBITS),np.uint8)))
    v={int(k):i for i,k in enumerate(vocab)}
    old=[]
    extra=[]
    for i,x in enumerate(raw['tokens']):
        if len(x)==8 and x[5] in v:old.append(v[x[5]])
        else:extra.append(i)
    assert len(set(old))==1363 and len(extra)==1985
    group=np.array(flags)[extra]
    count={k:int((group==k).sum()) for k in np.unique(group)}
    count['single_bpe']=sum(len(raw['tokens'][j])==8 for j in extra)
    X=W[extra]
    perm=np.random.default_rng(42).permutation(len(vocab))[:len(old)]
    return old,perm,X[group=='phrase'],X[group!='phrase'],dict(count=count,sha=sha)


def channels(f,T,L,S,common,rand):
    a=90*f.double()@T.T
    b=90*f.double()@L.T
    c=90*f.double()@S.T
    h=t.stack([x.amax(1) for x in (a,b,c)],1).amax(1,keepdim=True)
    return [(x-h).exp() for x in [a,b,c,a[:,common],a[:,rand]]]


def all_scores(q,p):
    a,b,c,d,e=[u@v.T for u,v in zip(q,p)]
    x,y,z,g,h=[v.sum(1) for v in p]
    l,m,n,r,s=[u.sum(1,keepdim=True) for u in q]
    return dict(p376=a/x/l,common=d/g/r,random=e/h/s,things=(d+b+c)/(g+y+z)/(r+m+n),
             test=(a+b+c)/(x+y+z)/(l+m+n),phrase=(a+b)/(x+y)/(l+m),
             other=(a+c)/(x+z)/(l+n),numerator=(a+b+c)/x/l,denominator=a/(x+y+z)/l)


@t.inference_mode()
def run(j,W,meta,parts):
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    common,rand,L,S,extra=parts
    def chan(x):return channels(x,T,L,S,common,rand)
    def score(q,b):return all_scores(chan(q),chan(b))['test']
    check=independent(score,Q,B)
    r=score(Q[:8],B[:11])
    union=t.cat([T,L,S])
    check['plain']=float((r-post(Q[:8].double(),union)@post(B[:11].double(),union).T).abs().max())
    assert max(check['max_abs']+[check['plain']])<1e-10
    p=[t.empty((len(B),u),device=T.device,dtype=t.float64) for u in (len(T),len(L),len(S),len(common),len(rand))]
    for i in range(0,len(B),512):
        sl=slice(i,i+512)
        for u,v in zip(p,chan(B[sl])):u[sl]=v
    names,labels_g,Y,pi=labels(j)
    rows={}
    for i in range(0,len(Q),512):
        sl=slice(i,i+512)
        scores=all_scores(chan(Q[sl]),p)
        scores['fp']=F[sl]@H.T
        for k,v in scores.items():
            rows.setdefault(k,[]).append(evaluate(v[:,pi],labels_g,Y[sl],j).cpu())
        if i%6144==0:print(j,i)
    y=Y.cpu().numpy()
    a={k:t.cat(z).double().numpy() for k,z in rows.items()}
    out=compare(a,y)
    cut=hypergeom.ppf(.95,len(B),np.bincount(labels_g.cpu().numpy()),200)[y]
    A=(a['p376'][:,4]==0)&(a['fp'][:,4]>cut)
    C=(a['fp'][:,4]==0)&(a['p376'][:,4]>cut)
    out['groups']={k:[int(((z[:,4]>cut)&m).sum()) for m in (A,C)] for k,z in a.items()}
    remove=(a['common']-a['p376']+a['things']-a['test'])/2
    add=(a['test']-a['p376']+a['things']-a['common'])/2
    assert np.allclose(remove+add,a['things']-a['p376'])
    out['effects']={k:[interval(e[:,i],y) for i in [0,1,2,3]] for k,e in [('remove',remove),('add',add)]}
    out['by_class']={name:{k:float(z[y==c,0].mean()) for k,z in a.items()} for c,name in enumerate(names)}
    out['vs_p376']={}
    for k,z in a.items():
        d=z[:,0]-a['p376'][:,0]
        leave=(d.sum()-np.bincount(y,weights=d))/(len(y)-np.bincount(y))
        out['vs_p376'][k]=[interval(d,y),int((np.bincount(y,weights=d)>0).sum()),float(leave.min()),float(leave.max())]
    assert abs(out['metrics']['p376'][0]-[76.442,75.322][int(j)-1])<.002
    out.update(inputs=hashes,bank=meta,extra=extra,check=check,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated())
    print(j,{k:round(z[0],3) for k,z in out['metrics'].items()},extra)
    print(out['effects']['add'][0],out['effects']['remove'][0])
    save('vocabulary_cross',j,out)


if __name__=='__main__':
    init()
    with t.inference_mode():
        W,_,meta=objects()
        parts=masks(W)
        for j in '12':run(j,W,meta,parts)
    print('DONE')
