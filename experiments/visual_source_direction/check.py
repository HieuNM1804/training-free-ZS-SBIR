"""P225. Test photo priors on raw margins after retrieval."""
from source import D,rd,sha,load,W,re,np,Path,json
from cones import lower,test
P=D/'P225'

def ratio(a,n):
    assert n.min()>=0 and n.sum()>0 and (a>=0).all() and (a<=n+1e-7).all() and (W@n>0).all()
    ci=np.quantile((W@a)/(W@n),[.025,.975]);up=int(sum(a>.05*n))
    return dict(value=a.sum()/n.sum(),ci=ci.tolist(),above=up,passed=bool(ci[0]>.05 and up>=17),weight=a.sum(),den=n.sum(),empty_classes=int(sum(n==0)),by_class=[float(i/j) if j>0 else None for i,j in zip(a,n)])

def compare(y,Q,a,b):
    _,ix=np.unique([re.sub(r'-[0-9]+\.png$','',str(p)) for p in Q],return_inverse=True)
    groups=np.split(np.argsort(ix),np.cumsum(np.bincount(ix))[:-1]);labels=np.array([y[g[0]] for g in groups]);assert len(groups)==2500 and np.all(np.bincount(labels)==100)
    A=a[:,[6,3]];B=b[:,[6,3]]
    G,C,win,I,V,ap,M,L=(b-a).T
    weights=np.stack([np.ones(len(G)),np.maximum(G-C,0),np.maximum(V,0)],axis=1)
    costs=[]
    for g in groups:
        assert (y[g]==y[g[0]]).all()
        v=lower(A[g],B[g],weights[g])
        u=np.minimum(weights[g][I[g]>2e-5].sum(0),weights[g][I[g]<-2e-5].sum(0))
        costs.append(np.stack([v[0],v[3],u]))
    costs=np.array(costs)
    by=np.stack([costs[labels==j].sum(0)for j in range(25)])
    totals=np.stack([weights[y==j].sum(0)for j in range(25)])
    assert (by[:,1]<=by[:,0]+1e-8).all()
    return {kind:{name:ratio(by[:,k,j],totals[:,j])for j,name in enumerate(['queries','wrong','credit'])}for k,kind in enumerate(['prior','signed','unit'])}


def main():
    test();out=dict(plan=sha(P/'plan.md'),code={f.name:sha(f)for f in sorted(Path(__file__).parent.glob('*.py'))})
    jobs=[('P207','NativeQOff','CLIP'),('P209','Center','Best202'),('P208','Best202','ProfileP')]
    for t,f,g in jobs:
        Q,y,h,R,m,x,err=load(t)
        if t=='P207':base=Q,y,h,R,x[:,m.index('Best202')]
        assert Q==base[0] and h==base[2];np.testing.assert_array_equal(base[1],y);np.testing.assert_array_equal(base[3],R);np.testing.assert_array_equal(base[4],x[:,m.index('Best202')])
        result=compare(y,Q,x[:,m.index(f)],x[:,m.index(g)])
        if t!='P208':assert result['prior']['queries']['weight']==0
        out[t]=dict(source=sha(D/t/'validation.json'),before=f,after=g,results=result,err=err)
        print(t,f,g)
        for k,v in result.items():
            for n,q in v.items():print(k,n,q['weight'],np.round([q['value'],*q['ci']],6),q['above'],q['passed'])
    data=(json.dumps(out,indent=1,allow_nan=False)+'\n').encode();path=P/'decision.json'
    if path.exists():assert data==path.read_bytes()
    else:path.write_bytes(data)
if __name__=='__main__':main()
