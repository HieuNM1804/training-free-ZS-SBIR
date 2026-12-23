"""Estimate AP recoverable by competing with the first sketch name."""
from .role_readspread_report import p,d,sha,np,W

def main():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];n=np.bincount(y)
    assert len(y)==14179 and len(n)==25 and len(r['g'])==17100
    def ci(label,x):
        z=np.stack([np.bincount(y,v,minlength=25) for v in np.asarray(x).reshape(len(y),-1).T],1)
        u=100*(W@z)/(W@n)[:,None];lo,hi=np.quantile(u[1:],[.025,.975],0)
        print(label,' '.join('%+.5f [%.5f, %.5f] %d/25'%row for row in zip(u[0],lo,hi,(z>0).sum(0))))
    for i,name in enumerate(('role_baxis','role_naxis')):
        f=d/(name+'.npz');v=np.load(f);a=v['data']
        assert v['code']==sha(p.with_name(name+'.py')) and v['ev']==r['ev']
        assert v['ref']==sha(d/'native_support.npz') and v['dev']==str(i) and v['check']<1e-8
        assert a.shape==(14179,15) and np.isfinite(a).all() and a.min()>=0 and a.max()<1.000002
        print(name,sha(f),v['gpu']);err=np.abs(a[:,:2]-r['BN'[i]][:,:2]);print('max/mae',err.max(0),err.mean(0))
        assert err.mean(0).max()<1e-6
        b,h,z=a[:,:12].reshape(len(y),3,4)[:,:,[0,2]].transpose(1,0,2)
        ci('base',b);ci('head',h);ci('rest',z)
        for k,s in [('head',h),('rest',z)]:
            ci(k+' benefit',(s-b).clip(min=0));ci(k+' loss',(b-s).clip(min=0))
        ci('three point gain',np.maximum.reduce([b,h,z])-b)
        ci('head over rest positive',(h-z).clip(min=0));ci('rest over head positive',(z-h).clip(min=0))
        cap=a[:,12:14];gap=np.maximum(b[:,0,None],np.stack([h[:,0],z[:,0]],1))-cap
        print('official above cap',gap.max(0),(gap>1e-6).sum(0),gap.clip(min=0).mean(0))
        ci('continuous cap gain',cap.max(1)-b[:,0]);ci('cap on sides',cap-b[:,0,None]);ci('trapped loss',1-cap.max(1))
if __name__=='__main__':main()
