"""Test whether localization dependence follows domain or rank direction."""
from .role_readspread_report import p,d,sha,np,W

def ci(label,x):
    u=100*(W@x);lo,hi=np.quantile(u[1:],[.025,.975],0)
    print(label,' '.join('%+.5f [%.5f, %.5f] %d/25'%row for row in zip(u[0],lo,hi,(x>0).sum(0))))

def main():
    r=np.load(d/'native_support.npz');g=r['g'];q=g[r['s']];n=np.stack([np.bincount(v) for v in (q,g)])
    assert n.shape==(2,25) and n.min()>0 and n.sum(1).tolist()==[14179,17100]
    for i,name in enumerate(('role_breverse','role_nreverse')):
        f=d/(name+'.npz');v=np.load(f);a=v['sums']
        assert v['code']==sha(p.with_name(name+'.py')) and v['ev']==r['ev']
        assert v['ref']==sha(d/'native_support.npz') and v['dev']==str(i)
        assert v['ck']==r['ck'] and v['wb']==sha(p.with_name('role_writebind.py'))
        print(name,sha(f),v['gpu']);print('maxerr',v['check'].max())
        assert v['check'].max()<5.e-5 and v['check'][:,[1,2,4]].max()<1.e-12
        old=np.load(d/('role_bplace.npz','role_nplacechunk.npz')[i])
        np.testing.assert_allclose(a[:,0].transpose(1,0,2),old['sums'],atol=1e-7,rtol=0)
        assert a.shape==(5,2,25,4) and np.isfinite(a).all()
        base,c,u,j,k=a/n[None,:,:,None]
        assert (a>=0).all() and (a<=n[None,:,:,None]+1e-4).all()
        D=c-u-j+k
        for t,axis in enumerate(['forward','reverse']):
            for key,x in [('base',base),('sketch',c-u),('photo',j-k),('D',D),('head sketch',base-c),('head photo',base-j)]:ci(axis+' '+key,x[t])
        ci('domain',(D[0]+D[1])/2);ci('role',(D[0]-D[1])/2)
if __name__=='__main__':main()
