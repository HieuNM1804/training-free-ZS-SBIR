from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay';e=d.parent/'fixed-prefix-routing/results'
sha=lambda t:sha256(t.read_bytes()).hexdigest()
assert sha(d/'paired_inversions-plan.md')=='dd465930dd9625d6c2c11128677695158bc1280644e8ac256b8aef862e00e9ed'
r=np.load(d/'paired_inversions.npz');m=np.load(d/'radial.npz');s=r['s'];y=r['y'];x=r['x'].astype(float);ap=r['ap']
assert x.shape==(2,14179,6,5) and r['err']<1e-5 and r['code']==sha(p.with_name('paired_inversions.py'))
assert r['tokens']=='9be56b19c167517729e9445c31ff8a3379ef49d1af52447b86647fb4b82cc8b4'
for k in ['y','sketch','photo']:np.testing.assert_array_equal(r[k],m[k])
np.testing.assert_array_equal(r['base'],m['code']);np.testing.assert_array_equal(s,m['src'])
np.testing.assert_array_equal(r['g'][s],y);assert len(r['g'])==17100
b=np.load(e/'explicit-sketchy_1.npz');w=np.load(e/'compare-sketchy_1.npz')
for t in [b,w]:
    np.testing.assert_array_equal(t['class_id'],y);np.testing.assert_array_equal(t['source_id'],s)
ref=np.stack([m['a'][3,:,0],b['explicit_b1'][:,0],w['raw'][:,0]],1);err=abs(ap-ref)
print(r['gpu'],r['code'],sha(d/'paired_inversions.npz'));print('mAP',100*ap.mean(0),'max',err.max(0),'mae',err.mean(0))
assert err[:,0].max()<4e-7 and err.max()<.001 and err.mean(0).max()<1e-5
assert x.min()>=0 and x.max()<=1 and (x[...,3]<=x[...,2]).all() and (x[...,2]<=x[...,:2].min(3)).all()
loss=1-ap[:,0];has=np.bincount(s)[s]>1;bad=(np.load(d/'redraw_peak.npz')['x'].argmax(2)!=y[:,None]).all(1);assert bad.sum()==2032
print('redraw coverage',sum(has),'loss excluded',100*loss[~has].sum()/len(y))

B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
assert np.all(x[...,2]-x[...,3]<=x[...,4])
assert np.max(abs(x*2048-np.round(x*2048)))==0
names=['original','same','different','positive','negative','both photos']
for tag,mask in [('all',y>=0),('persistent',bad)]:
 print(tag,mask.sum());weights=loss*mask
 def stat(key,z,require_peer=False):
    w=weights*has if require_peer else weights
    num=np.bincount(y,z*w,minlength=25);den=np.bincount(y,w,minlength=25);assert min(B@den)>0
    lo,hi=np.quantile(100*(B@num)/(B@den),[.025,.975]);print('%s %.5f [%.5f,%.5f] %d/%d'%(key,100*num.sum()/den.sum(),lo,hi,(num>0).sum(),(den>0).sum()));return lo
 v=x.mean(0);stat('B1',v[:,0,0]);stat('W0',v[:,0,1]);stat('ties either',v[:,0,4]);print('joint in lost AP',100*(weights*v[:,0,2]).sum()/len(y))
 print('joint by seed',100*np.average(x[:,:,0,2],weights=weights,axis=1))
 for h in [2,3]:
    print('joint' if h==2 else 'strict')
    z=v[:,:,h]
    for i,k in enumerate(names):stat(k,z[:,i],i==1)
    tests=[stat('drop redraw',z[:,0]-z[:,1],True)]
    for j in [3,4]:
        stat('drop '+names[j],z[:,0]-z[:,j]);tests.append(stat('redraw drop minus '+names[j]+' drop',z[:,j]-z[:,1],True))
    print('query criterion',min(tests)>0)
