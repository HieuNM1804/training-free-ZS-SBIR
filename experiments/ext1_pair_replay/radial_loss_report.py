from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda a:sha256(a.read_bytes()).hexdigest()
assert sha(d/'radial_loss-plan.md')=='74684d177a04240acb89f5c15a9ceac57b2923729132a10903eae6513a814eef'
f=np.load(d/'radial_loss.npz');m=np.load(d/'radial.npz');g=np.load(d/'mass_profile.npz')['gl'];y=f['y'];x=f['x'];a=f['a'];names=f['names']
assert f['code']==sha(p.with_name('radial_loss.py')) and f['base']==m['code']
for k in ['sketch','photo']:assert f[k]==m[k]
np.testing.assert_array_equal(y,m['y']);loss=x.sum(1);ap=m['a'][3,:,0].astype(float)
assert (x[np.arange(len(y)),y]==0).all() and x.min()>=0
for v in a:np.testing.assert_allclose(v.sum(1),loss,atol=1.e-10)
np.testing.assert_allclose(loss,1-ap,rtol=0,atol=4.e-7)
print(f['gpu'],f['code'],sha(d/'radial_loss.npz'));print('error max',max(abs(loss+ap-1)),'total',100*loss.mean())
W=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);n=np.bincount(y)
def stat(k,v):
    t=np.bincount(y,v);lo,hi=np.quantile(100*(W@t)/(W@n),[.025,.975]);print('%s %.5f [%.5f, %.5f] %d/25'%(k,v.mean()*100,lo,hi,sum(t>0)))
t=a.mean(0);print('two seeds costs',a.mean(1)*100)
for tag,val in [('photo wrong',t[:,:4].sum(1)),('photo right redraw wrong',t[:,4:6].sum(1)),('photo right redraw right',t[:,6:8].sum(1)),('no redraw',t[:,8]),('source dependence',t[:,5]-t[:,6]),('photo and both alternates right',t[:,7]),('largest distractor per sketch',x.max(1))]:stat(tag,val)
B=np.stack([x[y==c].sum(0)*100/len(y) for c in range(25)]);G=np.bincount(g);h=G[None,:]/(len(g)-G[:,None]);print('top 10 class pairs')
for i,j in list(zip(*np.unravel_index(B.ravel().argsort()[::-1],B.shape)))[:10]:print(names[i],names[j],round(B[i,j],4),round(B[i,j]/B[i].sum()/h[i,j],2))
print('total top 3,10',np.sort(B.ravel())[-3:].sum(),np.sort(B.ravel())[-10:].sum())

# Exploratory recurrence with equal weight per alternative drawing and original AP weights.
s=m['src'];same=np.bincount(s)[s]-1;other=n[y]-same-1;keep=same>0
mass=x/np.where(loss>0,loss,1)[:,None];assert np.all(loss>0)
def recurrence(u):
    a=np.zeros((len(g),25));np.add.at(a,s,u);c=np.zeros((25,25));np.add.at(c,y,u)
    v=(x*(a[s]-u)).sum(1)/np.maximum(1,same);w=(x*(c[y]-a[s])).sum(1)/other
    return np.where(keep,v,0),np.where(keep,w,0)
for desc,u in [('random loss class',mass),('top class',np.eye(25)[x.argmax(1)])]:
    v,w=recurrence(u);stat(desc+' same',v);stat(desc+' different',w);stat(desc+' excess',v-w)
    print('shares',desc,v.mean()/loss[keep].sum()*len(y),w.sum()/loss[keep].sum())
base=d.parent/'fixed-prefix-routing/results';b=np.load(base/'explicit-sketchy_1.npz');c=np.load(base/'compare-sketchy_1.npz');i,j=np.load(d/'reciprocal.npz')['pairs'][:,:2].T
assert (s[i]==s[j]).all() and (i!=j).all();wt=1/np.bincount(s[i])[s[i]];delta=ap[i]-ap[j]
for ref in [b,c]:
    np.testing.assert_array_equal(ref['source_id'],s);np.testing.assert_array_equal(ref['class_id'],y)
for nm,ref in [('B1',b['explicit_b1']),('W0',c['raw']),('product',c['product'])]:
    stat('RR minus '+nm,ap-ref[:,0]);sign=np.sign(ref[i,0]-ref[j,0]);val=.5*(1+sign*np.sign(delta));u=wt*abs(delta)
    t=np.bincount(y[i],val*u);den=np.bincount(y[i],u);print(nm,'direction aligned %.4f'% (t.sum()/den.sum()),np.quantile((W@t)/(W@den),[.025,.975]))
    if nm=='B1':
        z=np.bincount(y,ap-ref[:,0])*100/len(y);ind=np.argsort(z)[-3:];print(names[ind],z[ind],z.sum()-z[ind].sum());print('minus largest class range',np.min((z.sum()-z)/(1-n/len(y))),np.max((z.sum()-z)/(1-n/len(y))))
