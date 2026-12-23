"""Artificial vectors only. Check baseline equivalence and each donor permutation."""
from .role_bphotolevel import np,t,measure,exchange,assess,pv,source,tie_mean
from torch.nn.functional import normalize

@t.inference_mode()
def run():
    t.set_num_threads(1);t.manual_seed(42)
    from itertools import permutations,product
    v=t.tensor([[1.,1.,.5,.5,.5,0.]])
    cases=0
    for pattern in product(range(2),repeat=6):
        if not sum(pattern):continue
        target=tie_mean(v,t.tensor(pattern),t.tensor([1]))[0].numpy()
        hits=np.array([a+b+pattern[-1:] for a in permutations(pattern[:2]) for b in permutations(pattern[2:5])])
        truth=(hits*hits.cumsum(1)/np.arange(1,7)).sum(1).mean()/sum(pattern)
        np.testing.assert_allclose(target,[truth,sum(pattern)/6],rtol=0,atol=1.e-12)
        cases+=1
    print('exact tie checks',cases)
    def unit(n):return normalize(t.randn(n,512),dim=1)
    g=unit(141);g[1]=g[0];q=unit(13);lab=t.arange(len(g))%4;lab[1]=lab[0];y=t.arange(len(q))%4
    for b in (True,False):
        if b:
            m=pv.rebuild(unit(601),unit(601),device='cpu');P=source(m,q).softmax(1);A=m.output_atoms
            Q=P/(P@A).norm(dim=1,keepdim=True);R=g.double()@A.T
            ref=pv.query(m,q,601,30.)@g.T
            err=abs(ref-Q@R.T).max().item();assert err<1.e-6;print('reconstruction',err)
        else:
            Q=(100*(q@unit(32875).T)).softmax(1);R=(100*(g@unit(32875).T)).softmax(1)
        R[:,0]=R.max(1).values+.001
        if not b:R=R/R.sum(1,keepdim=True)
        T=measure(R,Q,lab,y,b);a=T['scores']
        assert np.isfinite(a).all()
        mapping=T['maps'][0]
        assert t.equal(lab[mapping],lab)
        rows=[]
        for g0 in [R,R[mapping]]:
            scores=((Q@g0.T).float()+1)*.5
            val,order=scores.topk(len(lab),1)
            hit=(lab[order]==y[:,None]).int()
            edge=t.cat((val[:,1:]!=val[:,:-1],t.ones((len(q),1),dtype=t.bool)),1)
            rows.append((val,hit,edge))
        (v,h,e),(w,j,k)=rows
        assert t.equal(v,w) and t.equal(e,k)
        assert t.equal(h.cumsum(1)[e],j.cumsum(1)[e])
        changed=(h!=j).any(1).numpy()
        assert np.array_equal(a[0,~changed],a[1,~changed])
        print('reordered ties',sum(changed),'metric max',abs(a[0]-a[1]).max(0))
        for i,mapping in enumerate(T['maps']):
            assert (mapping!=np.arange(len(mapping))).sum()>120
            V,_=exchange(R,t.from_numpy(mapping))
            assert t.equal(V.sort(1).values,R[mapping].sort(1).values)
            assert t.equal(V.argmax(1),R.argmax(1))
            np.testing.assert_array_equal(a[2+i],assess(Q,V,lab,y)[0])
        print('pass',b,a.shape)

if __name__=='__main__':run()
