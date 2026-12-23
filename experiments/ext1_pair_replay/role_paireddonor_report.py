"""Recipient-fixed within-source domain substitution and category contrasts."""
from pathlib import Path
import hashlib
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(a):return hashlib.sha256(a.read_bytes()).hexdigest()
assert sha(d/'role_paireddonor-plan.md')=='8ceefdf62776319d322193f981b807ba968425fa26f9bd513675f45666f65c36'
f=np.load(d/'role_paireddonor.npz');r=np.load(d/'role_writecycle.npz');a=f['a']
assert f['code']==sha(p.with_name('role_paireddonor.py')) and f['rm']==r['rm'] and f['ck']==r['ck'] and f['ref']==r['ref']
t=np.load(d/'radial.npz');x=f['qi'];n=f['near'];l=f['far'];ix=np.arange(2500)
assert a.shape==(26,25,4) and np.isfinite(a).all() and np.allclose(t['src'][x],f['src']) and len(np.unique(f['src']))==2500
assert np.array_equal(t['y'][x],ix//100) and (n//100==ix//100).all() and (l//100!=ix//100).all()
for j in [n,l]:assert np.array_equal(np.sort(j),ix) and (j!=ix).all()
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])*4
print(f['gpu'],sha(d/'role_paireddonor.npz'),'mAP P100 win99 win98')
def show(tag,x):
    v=w@x;parts=np.vstack([v[0],np.quantile(v[1:],[.025,.975],axis=0)]).T
    print(tag,' '.join('%.4f [%.4f,%.4f]'%tuple(z) for z in parts),(x>0).sum(0))
for tag,V in zip(['z','cos'],[a[:13],a[13:]]):
    show(tag,V[0]);sn,sf,pn,pf=V[1:].reshape(4,3,25,4)
    C=(sn+pn-sf-pf)/2;D=(sn+sf-pn-pf)/2
    for k,name in enumerate(('B','S','full')):
        print(tag,name,'SN SF PN PF',np.round(V[1+k::3].mean(1)[:,0]*100,4))
        for label,F in [('class',C),('domain',D),('interaction',sn-pn-sf+pf)]:show(tag+' '+name+' '+label,F[k])
    show(tag+' classS-classB',C[1]-C[0]);show(tag+' classS-domainS',C[1]-D[1])
