"""P111, observer statistics. No output from this module goes to the worker."""
import numpy as np
MODES=('CLIP','FP','Qproj','Pproj','Both','Sham','QA','QD','AngleA','AngleD','Solo','AngleS','Init','PA','PD','BothA')
CONTEXT=(('FP','CLIP'),('FP','Qproj'),('FP','Pproj'))
TEST=('QA','QD','AngleA','AngleD','Sham')
GROUPS=('reference_right_base_wrong','both_wrong','both_right','reference_wrong_base_right')
SHAPE=(4,4,3,3,16)

def neighbors(x,rel):
    p=np.flatnonzero(rel)
    n=np.flatnonzero(~rel)
    n=n[x[n].argsort()]
    s=x[n]
    higher=s.searchsorted(x[p],'right')
    lower=s.searchsorted(x[p],'left')-1
    r=1+len(x)-higher-np.sort(x[p]).searchsorted(x[p],'right')
    a=np.r_[higher,lower]
    k=np.flatnonzero((a>=0)&(a<len(n)))
    idx=a[k]
    duplicate=np.diff(s)==0
    unique=~(np.r_[False,duplicate]|np.r_[duplicate,False])
    k=k[unique[idx]]
    return p[k%len(p)],n[a[k]],r[k%len(p)]

def measure(pred,rel):
    assert pred.shape==(16,len(rel)) and rel.dtype==bool and np.isfinite(pred).all()
    out=np.zeros(SHAPE,np.float64)
    for cells,(base,ref) in zip(out,CONTEXT):
        p,n,r=neighbors(pred[MODES.index(base)],rel)
        delta=pred[:,p].astype(float)-pred[:,n]
        a,b=delta[[MODES.index(base),MODES.index(ref)]]
        assert np.all(a!=0)
        mask=b!=0
        g=2*(a>0)+(b<0)
        bands=np.searchsorted([200,1000],r)
        gaps=np.searchsorted([1e-5,1e-4],abs(a))
        bins=((3*g+bands)*3+gaps)[mask]
        d=delta[[MODES.index(k) for k in TEST]]
        stats=np.vstack([np.ones(len(a)),d-a,d*a<0,d==0])
        for dest,src in zip(cells.reshape(-1,16).T,stats):
            dest[:]=np.bincount(bins,src[mask],minlength=len(dest))
    # Average over every positive-negative pair by linearity, no sampling.
    a=pred.astype(np.float64)
    out[3,0,0,0]=a[:,rel].mean(1)
    out[3,0,0,1]=a[:,~rel].mean(1)
    out[3,0,0,2]=a.std(1)
    assert (out[3,0,0,2]>0).all()
    return out
