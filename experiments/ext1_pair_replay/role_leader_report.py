"""Verify paired photo interventions and label-assisted bounds."""
from .role_readspread_report import d,p,sha,W,np

r=np.load(d/'native_support.npz');y=r['g'][r['s']];den=W@np.bincount(y)

def ci(k,x,b):
    z=100*(W@np.bincount(y,weights=x-b))/den
    print('%-16s %.6f  %+.6f [%+.6f,%+.6f] %d/25'%(k,x.mean()*100,z[0],*np.quantile(z[1:],[.025,.975]),sum(np.bincount(y,weights=x-b)>0)))

def report(h):
    k='n' if h=='N' else 'b';f=d/f'role_{k}leader.npz';a=np.load(f)
    assert a['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['ck']==r['ck']
    assert a['code']==sha(p.with_name('role_bleader.py')) and str(a['dev'])==str(int(k=='n'))
    assert a['trace']==np.load(d/'role_bleader.npz')['trace']
    s=a[h+'S'].astype(float);u=a[h+'U'];ap=s[:,:,0];v=ap[0]
    assert np.array_equal(s[0],np.load(d/f'role_{k}cycleword.npz')[h+'0'][:,:2])
    assert len(v)==14179 and np.isfinite(s).all() and np.isfinite(u).all()
    assert (u[0]+1e-6>=v).all() and (u[1]+1e-6>=ap[2]).all()
    assert (np.diff(u,axis=0)>=-1e-12).all() and (u[2]+1e-6>=ap).all()
    w=a[h+'id'][:,0];j=a[h+'perm'];rev=a[h+'swap'];pre=a[h+'pre'];gap=a[h+'gap']
    assert np.array_equal(j[j],np.arange(17100)) and np.array_equal(w,w[j])
    assert np.array_equal(rev,pre[:,0]<pre[:,1]) and np.all(gap>=0)
    print(h,a['gpu'],a['dev'],sha(f),'rev',rev.sum(),'changed',sum(rev!=rev[j]))
    for name,x in zip(['base','all','rev','matched','wrong_down','right_down'],ap):ci(name,x,v)
    for name,x in zip(['ties','rev_bound','free_bound'],u):ci(name,x,v)
    ci('rev vs matched',ap[2],ap[3]);ci('rev P100',s[2,:,1],s[0,:,1])
if __name__=='__main__':
    for h in 'BWN':report(h)
