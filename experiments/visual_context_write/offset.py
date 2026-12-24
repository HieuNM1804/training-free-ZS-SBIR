"""Post-score only. Fixed-gallery balanced contrast, including the source at unit weight."""
import numpy as np

def parts(v,ids,N):
    R=v[:,:,12]
    assert (R==R[:,:1]).all() and np.all((R>1)&(R<N))
    pos=((R-1)*v[:,:,6]+v[:,:,5])/R
    mu=(R*pos+(N-R)*v[:,:,7])/N
    within=pos-mu
    c=np.unique(ids);freq=np.array([np.unique(R[ids==k]).item() for k in c]);assert freq.sum()==N
    means=np.array([within[ids==k].mean(0) for k in c]);assert np.array_equal(c,np.arange(len(c)))
    return within,means,freq/N

def offset(z,b):
    from report import write, MODES
    ids=z['class_ids'];v=z['path_data'][:,:,0,:];within,means,pi=parts(v,ids,17100)
    result=dict(note='Fixed gallery. Only the original full weighted estimate exactly cancels arbitrary row and column offsets.',pi=pi,full=pi@means,columns=list(MODES))
    for i,j in [(1,0),(2,1),(4,3),(1,4),(6,5),(6,8),(6,9),(14,6)]+[(a,1) for a in range(3,16)]:
        d=means[:,i]-means[:,j];x=within[:,i]-within[:,j];r=x-d[ids]
        spread=b.total(r*r)/b.weight
        row=result[MODES[i]+'-'+MODES[j]]=dict(delta=b.ci(d*pi,pi),within_rms=np.sqrt(spread@pi),classes=d)
        assert abs(row['delta']['mean']-pi@d)<1.e-12
    write('offset.json',result)
if __name__=='__main__':
    from report import load,Bootstrap
    meta,z=load();offset(z,Bootstrap(z['class_ids']))
