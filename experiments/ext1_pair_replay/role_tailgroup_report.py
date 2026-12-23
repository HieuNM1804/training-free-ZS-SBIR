"""Ext-1, interventions on groups disjoint from the two largest entries."""
import json
from .role_sourceidentity_report import load,np,d,p,sha,W

def data(k,details=False):
    q,_,s,y=load(k);y=y[s];n=len(y);ix=np.arange(n)
    names=json.loads((d.parent/'ext1-visual-error-audit/results/zero.json').read_bytes())['classes']
    f=d/'role_b1coverage.json';assert sha(f)=='8119293384855024b35671f2f82b0137e69f16e4cb39ebc67b2cce2bb8431fa9'
    j=json.loads(f.read_bytes())['indices'];l=np.array([j[z.lower().replace('_',' ')] for z in names])
    if k=='N':
        u,v=[np.load(d/f'role_{i}sharedcomp.npz')['idx'] for i in 'bn']
        m=dict(zip(u,v));out=np.setdiff1d(np.arange(32875),v)
        ids=np.array([m.get(i,-1) if i<601 else out[i-601] for i in l]);size=32875
    else:ids=np.where(l<601,l,-1);size=601
    c=ids[y];assert len(np.unique(ids[ids>=0]))==sum(ids>=0)
    ok=(c>=0)&(q!=c[:,None]).all(1);eligible=ok.copy();results=[]
    a=np.load(d/f'role_{k.lower()}onepanel.npz');r=np.load(d/'native_support.npz')
    assert a['code']==sha(p.with_name('role_bonepanel.py')) and a['ref']==sha(d/'native_support.npz') and a['ck']==r['ck']
    for seed in (43,44):
        groups=np.random.default_rng(seed).permutation(size)%16;h=groups[q];t=groups[c];ok&=(h!=t[:,None]).all(1)
        x=a[k+str(seed)];ap=x[:,1:17];assert np.abs(x[:,0]-r[k][:,0]).mean()<1e-5
        ctrl=np.ones_like(ap,bool);ctrl[ix[:,None],h]=False;ctrl[ix,t]=False
        tot=(ap*ctrl).sum(1);cnt=ctrl.sum(1);v=ap[ix,t]
        mult=np.bincount(groups[ids[ids>=0]],minlength=16)*ctrl
        den=mult.sum(1);assert (den>0).all()
        null=((tot[:,None]-cnt[:,None]*ap)*mult).sum(1)/(den*(cnt-1))
        results.append(np.stack([tot/cnt-v,x[:,0]-v,null]))
    if details:return y,ok,q,ids,size,a
    return y,eligible,ok,np.array(results)

def stat(y,m,x):
    b=W@np.bincount(y[m],minlength=25);a=np.bincount(y[m],weights=x[m],minlength=25)
    z=100*(W@a)[b>0]/b[b>0];return np.round([z[0],*np.quantile(z[1:],[.025,.975]),sum(a>0)],5)

def report():
    rows=[data(k) for k in 'BN'];joint=rows[0][2]&rows[1][2]
    assert np.array_equal(rows[0][0],rows[1][0])
    for k,(y,e,ok,X) in zip('BN',rows):
        print(k,'outside, group overlap, separate',e.sum(),sum(e&~ok),ok.sum())
        x=X.mean(0)
        for name,m in [('main',ok),('common',joint)]:
            print(name,m.sum(),len(np.unique(y[m])))
            for j,label in enumerate(['group','full','null']):
                print(label,'seeds',np.round(100*X[:,j,m].mean(1),5),'estimate',stat(y,m,x[j]),'total',stat(y,np.ones_like(m),m*x[j]))
            print('net',stat(y,m,x[0]-x[2]))
        print('same sign',np.round(100*(X[:,0,ok]>0).all(0).mean(),5))
    print('common N-B',stat(y,joint,rows[1][3][:,0].mean(0)-rows[0][3][:,0].mean(0)))

if __name__=='__main__':report()
