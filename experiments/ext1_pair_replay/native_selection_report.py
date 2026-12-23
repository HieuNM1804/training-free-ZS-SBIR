"""Source selection versus matching a specific source, on already fixed measurements."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
r=np.load(d/'native_support.npz')
q=np.load(d/'native_prediction.npz');f=np.load(d/'refine_ambiguity.npz')
for a,k in [(q,'native_prediction'),(f,'refine_ambiguity')]:
    assert a['code']==sha(p.with_name(k+'.py')) and a['ref']==sha(d/'native_support.npz')
s=r['s'];g=r['g'];y=g[s];n=np.bincount(y);m=np.bincount(g)
has=np.bincount(s,minlength=len(g))>0
np.testing.assert_array_equal(np.bincount(g[has]),np.full(25,100))
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def stat(name,t):
    if len(t)==len(y):t=np.bincount(y,t)
    v=(B@t)/(B@n)
    print('%s %+.6f [%.6f, %.6f] %d/25'%(name,t.sum()/len(y),*np.quantile(v,[.025,.975]),sum(t>0)))
a=q['q'];actual=a[:,3]/a[:,6];other=a[:,5]/a[:,6]
factor=.99*m[y]/(m[y]-1)
within=factor*other
between=actual-within
stat('same class',actual)
stat('matched sources only',other)
stat('weighted within',within)
stat('weighted between',between)
stat('mean source vs extra',between*(m[y]-1)/(m[y]-100))
def part(z,mask):return np.bincount(g[mask],z[mask],minlength=25)
L=f['loss'][:,0]
for k,tag in enumerate(('z','h')):
    precision=[]
    for h,mask,size in [('source',has,100),('additional',~has,m-100)]:
        u=n-part(L[k],mask)*m/size
        precision.append(u)
        stat(tag+' mean precision at positives '+h,100*u)
    stat(tag+' within class source - additional',100*(precision[0]-precision[1]))
for h,mask in [('source',has),('additional',~has)]:
    stat('delta mAP on '+h+' positives',100*part(L[1]-L[0],mask))
    print('delta via '+h+' negative loss (no CI)',round(100*(f['loss'][1,1,mask]-f['loss'][0,1,mask]).sum()/len(y),6))
print('No class interval on the negative attribution as the query class is not retained.')
