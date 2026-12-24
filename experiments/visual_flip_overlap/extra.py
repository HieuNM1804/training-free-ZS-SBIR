from overlap import *

def extra(name):
    modes,pairs,z=load(name);x=read(DEST/(name+'.json'));y=z['class_ids'];a=6
    mat=np.random.default_rng(42).multinomial(25,[1/25]*25,size=10000)
    def ci(u,v=None):
        u,v=(np.bincount(y,weights=t) for t in (u,v));assert v.min()>0
        return [u.sum()/v.sum(),*np.percentile((mat@u)/(mat@v),[2.5,97.5])]
    def counts(u,v):
        rev=[u,v] not in pairs
        k=pairs.index([v,u] if rev else [u,v]);t=z['pair_changes'][:,k,4:6].T.astype(np.int64)
        return t[::-1] if rev else t
    n=z['joint'].sum((1,2,3));R=np.rint((17100-np.sqrt(17100**2-4*n))/2).astype(int)
    assert np.all(R*(17100-R)==n) and np.all(R<8550)
    f,g=counts(a,1);res={};ap=100*z['ap_all'].astype(float)
    for mode in x:
        b=modes.index(mode);h,i=counts(b,1);p,q=counts(a,b)
        np.testing.assert_array_equal(f-g-h+i,p-q)
        c,v,*_=bounds(f,g,h,i,p+q,R,0*R,R)
        o=np.maximum(ap[:,a],ap[:,b]);d=ap[:,a]-ap[:,b]
        assert abs(o.mean()-(ap[:,a].mean()+ap[:,b].mean()+x[mode]['absolute']['mean'])/2)<1e-8
        res[mode]=dict(jaccard200=ci(c,v),common=int(c.sum()),union=int(v.sum()),oracle=ci(o),gain=ci(o-ap[:,a]),delta=ci(d),opposite=int(((ap[:,a]-ap[:,1])*(ap[:,b]-ap[:,1])<0).sum()))
        print(mode,'joint200',np.round(ci(c,v),4),'oracle',np.round(ci(o),4),'gain',np.round(ci(o-ap[:,a]),4),res[mode]['opposite'])
    out=DEST/(name+'-extra.json');raw=json.dumps(res,indent=2).encode()
    if out.exists():assert out.read_bytes()==raw
    else:out.write_bytes(raw)
if __name__=='__main__':extra(sys.argv[1])
