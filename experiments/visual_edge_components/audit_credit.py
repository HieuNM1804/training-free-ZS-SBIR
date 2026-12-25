"""Check AP decomposition against full ranks and tied toy rankings."""
import numpy as np
from path_pairs import source_scores

def test_ties():
    rng=np.random.default_rng(0);n=0
    for N in (33,101,317):
        for _ in range(7):
            a=rng.integers(-3,4,(14,N)).astype('float32')/4
            rel=rng.random(N)<.25;rel[:2]=True;idx=0
            order=(-a).argsort(axis=1);v=source_scores(a,(a+1)*.5,order,rel,idx)
            for row,o,b in zip(v,order,a):
                h=rel[o];prec=np.cumsum(h)/(1+np.arange(N));src=np.where(o==idx)[0][0]
                assert abs(row[8]+prec[src]/rel.sum()-prec[h].sum()/rel.sum())<1e-10
                assert np.isclose(row[2],np.mean([float(b[idx]>b[j])+.5*(b[idx]==b[j]) for j in np.flatnonzero(rel) if j!=idx]));n+=1
    return n

def full(z):
    n=z['joint'].sum((1,2,3));R=np.rint((17100-np.sqrt(17100**2-4*n))/2).astype(int)
    assert np.all(R*(17100-R)==n)
    a=z['path_data'][:,7];src=a[:,:,1]/(a[:,:,0]*R[:,None]);other=a[:,:,5]
    e=np.abs(src+other-z['ap_all'])
    assert e.max()<1.e-6
    assert np.all((src>=0)&(src<=1/R[:,None]+1.e-8))
    return dict(ties=test_ties(),cells=int(e.size),max_error=float(e.max()),source_limit_pp=float(100*(1/R).mean()),ap_source=list(100*src.mean(0)))
if __name__=='__main__':
    import report
    meta,z=report.load();data=full(z);print(data);report.write('geometry.json',data)
