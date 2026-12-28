import numpy as np,hashlib,json
from pathlib import Path as P
k=P(__file__).resolve().parent
r=k.parents[1]/'.method-worktrees/shared-prompt-error/docs/results/one-sketch/sq_go86'
d=k/'out89';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for folder in (r,d):
    meta=json.loads((folder/'summary.json').read_bytes())
    assert sha(folder/'paired.npz')==meta['paired_sha256'] and meta['queries']==14179 and meta['full']
    assert meta['audit_sha256']==sha(folder/'audit.json')
assert sha(d/'null89.npy')==(k/'log89').read_text().strip().split()[-1]
assert sha(d/'first.json')==sha(r/'first.json')
with np.load(r/'paired.npz') as a,np.load(d/'paired.npz') as b:
    for key in a.files:
        if key!='latency_s':np.testing.assert_array_equal(a[key],b[key],err_msg=key)
    loss=a['loss'];y=a['class_ids']
null=np.load(d/'null89.npy',allow_pickle=False);assert null.shape==(14179,3,4)
assert np.all(null[:,:,1]<=loss[:,:,0]+1e-12) and np.all(loss[:,:,0]<=null[:,:,2]+1e-12)
draws=np.random.default_rng(42).multinomial(25,[.04]*25,10000)
for name,bands in [('after200',[1,2]),('201-1000',[1]),('1001-end',[2]),('1-200',[0])]:
    obs=loss[:,bands,0].sum(1);den=loss[:,bands].sum((1,2))
    ex,lo,hi,anycls=null[:,bands].sum(1).T
    m=np.column_stack((obs,ex,den,anycls,obs-ex,lo,hi,np.ones(len(y))))
    classes=np.stack([m[y==i].sum(0) for i in range(25)])
    def pp(z):return 100*z[:,4]/z[:,7]
    print(name,'obs,matched,total,all-neg,excess,lower,upper AP',100*m.mean(0)[:-1])
    print('shares',obs.sum()/den.sum(),ex.sum()/den.sum(),'CI',np.quantile(pp(draws@classes),[.025,.975]),'LOO',pp(classes.sum(0)-classes).min(),pp(classes.sum(0)-classes).max(),'positive',sum(classes[:,4]>0))
