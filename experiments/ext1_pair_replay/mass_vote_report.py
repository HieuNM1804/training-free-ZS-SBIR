"""Paired Ext-1 source votes. No effect on feature extraction or ranks."""
from pathlib import Path
import numpy as np
from hashlib import sha256
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
f=np.load(d/'mass_vote.npz');g=np.load(d/'mass_agree.npz')
assert f['code']==sha256(p.with_name('mass_vote.py').read_bytes()).hexdigest()
for k in ['cache','source','evaluator']:assert f[k]==g[k]
np.testing.assert_allclose(f['ap'],g['ap'],atol=3e-7,rtol=0)
x=f['x'];assert x.shape==(25,2,4950,6)
i,n,j,m,r,t=x.transpose(3,0,1,2);a=2*i/n-1;b=2*j/m-1
c=(a+b)/2;v=(a-b)/2
np.testing.assert_allclose((1+c*c-v*v)/2,g['x'][...,0],rtol=0,atol=1e-12)
np.testing.assert_allclose((1+c*r)/2,g['x'][...,2],rtol=0,atol=1e-12)
print(f['code'],f['gpu'],sha256((d/'mass_vote.npz').read_bytes()).hexdigest())
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def test(k,z,mask):
    h=(z*mask[:,None,:]).sum(2)/mask.sum(1)[:,None];delta=h[:,1]-h[:,0]
    lo,hi=np.quantile(100*w@delta/25,[.025,.975]);print('%s B %.6f C %.6f delta %+.6f [%+.6f,%+.6f] positive %d/25'%(k,*(100*h.mean(0)),100*delta.mean(),lo,hi,sum(delta>0)));return lo>0
mask=np.ones_like(n[:,0],dtype=bool);ok=(n[:,0]>1)&(m[:,0]>1)
assert np.array_equal(ok,(n[:,1]>1)&(m[:,1]>1))
U=((1-a*a)/np.maximum(1,n-1)+(1-b*b)/np.maximum(1,m-1))/4
gates=[]
for valid,adj in [(mask,0),(ok,U)]:
    print('pairs',valid.sum());C=(c*c-adj)/2;D=-(v*v-adj)/2
    np.testing.assert_allclose(.5+C+D,g['x'][...,0],rtol=0,atol=1e-12)
    test('same',.5+C+D,valid);test('common',C,valid);test('contrast',D,valid);gates.append(test('common minus contrast',C-D,valid))
win=lambda d: (d>1e-12)+.5*(abs(d)<=1e-12)
test('both beat reference',win(a-r)*win(r-b),mask);test('correct',.5+v/2,mask);print('gate',all(gates))

# Direct counts of ordered distinct redraw pairs for both the positive and negative votes.
def distinct_product(positive,total):
    negative=total-positive
    numerator=positive*(positive-1)+negative*(negative-1)-2*positive*negative
    return numerator/np.maximum(1,total*(total-1))

q=(distinct_product(i,n)+distinct_product(j,m))/4
for direct,analytic in [(q+a*b/2,c*c-U),(q-a*b/2,v*v-U)]:
    np.testing.assert_allclose((direct-analytic)*ok[:,None],0,atol=1e-12,rtol=0)
assert ok.sum()==123651
print('Distinct redraw counts match both adjusted terms on both endpoints.')
