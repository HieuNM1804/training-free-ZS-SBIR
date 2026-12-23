"""Replay two-name tests with 25-class paired bootstrap on Ext-1."""
from .role_leader_report import d,p,sha,np,r,y,ci

def report():
    for dev,k in enumerate('bn'):
        file=d/f'role_{k}signmap.npz';a=np.load(file)
        assert a['code']==sha(p.with_name('role_bsignmap.py')) and a['ref']==sha(d/'native_support.npz')
        assert a['ev']==r['ev'] and a['ck']==r['ck'] and str(a['dev'])==str(dev)
        m=a['met'].astype(float);s=a['stats'];j=a['perm'];u=np.arange(49);r2=(u//7-3)**2+(u%7-3)**2
        assert (np.sort(j,1)==u).all() and (r2[j]==r2).all() and a['err'].max()<1e-8
        assert m.shape==(2,14179,2) and s.shape==(14179,4) and np.isfinite(m).all() and np.isfinite(s).all()
        assert (a['gap']>=0).all() and (a['idx'][:,0]!=a['idx'][:,1]).all()
        v,b=m[:,:,0];assert np.array_equal(m[0],np.load(d/f'role_{k}cycleword.npz')[k.upper()+'0'][:,:2])
        print(k,a['gpu'],sha(file),'relocated',np.mean(j!=u),'fraction negative',(s<0).mean(0))
        score=np.where(s.T<0,b,v)
        for name,x in zip(('baseline','all','ceiling','same','perm','attn','direct'),(v,b,np.maximum(v,b),*score)):ci(name,x,v)
        ci('same - perm',score[0],score[1]);ci('same - attn',score[0],score[2])
if __name__=='__main__':report()
