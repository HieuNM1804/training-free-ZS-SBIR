"""Paired class bootstrap on frozen Ext-1 predictions."""
from pathlib import Path
import hashlib,json,numpy as np
here=Path(__file__).resolve();root=here.parents[2];d=root/'docs/results/ext1-pair-replay';old=d.parent/'ext1-visual-error-audit/results'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'mvp-firsthit.npz';v=np.load(f);meta=json.loads(f.with_suffix('.json').read_bytes())
assert meta['split']=='sketchy_1' and meta['seen']==0 and sha(f)==meta['sha256']
for k,h in meta['sources'].items():
    assert sha(root/k)==h,k
ap=v['ap_p'][:,0].astype(float);assert np.isfinite(ap).all() and ap.shape==(14179,)
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
print('mAP P100',v['ap_p'].astype(float).mean(0)*100,'TV cosine',v['diag'].mean(0))
passed=ap.mean()>=.7139
for mode in ('zero','recorded'):
    source=old/(mode+'.npz');ref=json.loads(source.with_suffix('.json').read_bytes());z=np.load(source)
    assert ref['split']=='sketchy_1' and ref['sha256']==sha(source) and np.array_equal(z['query_index'],v['query_index'])
    if mode=='zero':
        assert ref['tensors']==meta['inputs'] and ref['coverage']==meta['coverage'] and ref['checkpoint']==meta['checkpoint']
        assert meta['frozen'][0]['error']<1e-6 and meta['seen']==ref['seen']==0
        np.testing.assert_allclose(v['diag'][:,0],np.load(old/'support.npz')['sketch'][:,1],atol=1e-6)
    y=z['class_id'];base=z['ap_p'][:,0].astype(float);diff=100*(ap-base);group=np.bincount(y,diff)
    ci=np.quantile((boot@group)/(boot@np.bincount(y)),[.025,.975]);passed=passed and ci[0]>0
    print(mode,'baseline',100*base.mean(),'delta',diff.mean(),'CI',ci,'classes up',sum(group>0))
print('gate',bool(passed))

# Post-hoc paired treatment response, same source and flat count. Average by source first.
z=np.load(old/'zero.npz');s=np.load(old/'support.npz')['sketch'];pairs=np.load(d/'reciprocal.npz')['pairs'];i,j,_,y=pairs.T
side=np.sign(s[i,1]-s[j,1]);k=(s[i,0]==s[j,0])&(side!=0);assert k.sum()==2225
u=np.where(side>0,i,j)[k];v1=np.where(side>0,j,i)[k];src=z['source_id'][u];_,first,inv=np.unique(src,return_index=True,return_inverse=True);c=y[k][first]
base=z['ap_p'][:,0].astype(float);da=100*(ap-base)
for key,values in [('high',da[u]),('low',da[v1]),('high minus low',da[u]-da[v1]),('baseline disadvantage',100*(base[v1]-base[u])),('MVP disadvantage',100*(ap[v1]-ap[u]))]:
    total=np.bincount(c,np.bincount(inv,values)/np.bincount(inv));n=np.bincount(c)
    print(key,*(f'{f:.6f}' for f in [total.sum()/n.sum(),*np.quantile((boot@total)/(boot@n),[.025,.975])]))
print('matched',len(u),len(c),'sources')

