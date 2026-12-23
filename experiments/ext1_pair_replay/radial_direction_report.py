from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay';e=d.parent/'fixed-prefix-routing/results'
sha=lambda a:sha256(a.read_bytes()).hexdigest()
assert sha(d/'radial_direction-plan.md')=='dc6689c87b7840e4e82eb4d1c5a8e53dab1a7fedad6924b940c0bed18fdfe8fd'
f=np.load(d/'radial.npz');s=f['src'];y=f['y'];R=f['a'][3,:,0].astype(float);b=np.load(e/'explicit-sketchy_1.npz');np.testing.assert_array_equal(s,b['source_id'])
B=b['explicit_b1'][:,0].astype(float);i,j=np.load(d/'reciprocal.npz')['pairs'][:,:2].T
assert (s[i]==s[j]).all() and (i<j).all() and len(i)==35852
blank=np.load(d/'redraw_sort.npz')['blank'];r=np.arange(len(y));a=np.load(d/'redraw_peak.npz');assert a['code']==sha(p.with_name('redraw_peak.py'))
x=a['x'].astype(float);A=np.linalg.norm(x-x.mean(2,keepdims=True),axis=2);assert A.min()>0
v=x[r,:,y];x[r,:,y]=-np.inf;M=v-x.max(2);D=M/A
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def part(z,u):return (.5*(z[:,2::2]-z[:,1::2])*(u[:,2::2]+u[:,1::2])).sum(1)
mag=part(A,D);di=part(D,A);total=part(M,np.ones_like(A));np.testing.assert_allclose(di+mag,total,atol=1e-13)
print('class wins',np.mean(M>0,0),'mean A',A.mean(0))
for mask in (i<j,blank[i]==blank[j]):
 l=i[mask];h=j[mask];c=y[l];wt=1/np.bincount(s[l])[s[l]];print(len(l),len(np.unique(s[l])))
 def diff(u):return u[l]-u[h]
 for k,T in [('R',R),('B',B)]:
    def cov(u):return np.bincount(c,diff(u)*diff(T)*wt)
    def ratio(tag,t,n):
        assert min(boot@n)>0
        print(k,tag,round(t.sum()/n.sum(),6),np.quantile((boot@t)/(boot@n),[.025,.975]))
    ratio('direction share',cov(di),cov(total));ratio('direction minus magnitude',cov(di-mag),cov(total))
    ratio('direction covariance after/before',cov(D[:,4]),cov(D[:,0]));ratio('margin covariance after/before',cov(M[:,4]),cov(M[:,0]))

# Post hoc endpoint transitions. All costs are on the original denominator.
loss=np.load(d/'radial_loss.npz')['x']; win=M>0; k=x.argmax(2)
np.testing.assert_allclose(1-R,loss.sum(1),rtol=0,atol=4.e-7)
N=boot@np.bincount(y)
def expense(label,mask):
    vals=np.bincount(y,mask*loss.sum(1));ci=np.quantile(100*(boot@vals)/N,[.025,.975]);print(label,int(mask.sum()),'RR %.6f [%.6f, %.6f] B %.6f direct %.6f'%(100*vals.sum()/len(y),*ci,100*((1-B)*mask).mean(),100*(mask*loss[r,k[:,-1]]).mean()))
for l in (0,1):
 for h in (0,1):expense('endpoint %s-%s'%(l,h),(win[:,0]==l)&(win[:,-1]==h))
expense('never win',~win.any(1));expense('never win same rival',~win.any(1)&(k==k[:,:1]).all(1));expense('new error kept at end',win[:,0]&~win[:,-1]);expense('lost at MLP10',win[:,1]&~win[:,2]);expense('lost at MLP11',win[:,3]&~win[:,4]);expense('any MLP loss kept',((win[:,1]&~win[:,2])|(win[:,3]&~win[:,4]))&~win[:,4]);expense('all correct',win.all(1))
