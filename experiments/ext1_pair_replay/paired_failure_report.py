from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay';e=d.parent/'fixed-prefix-routing/results'
sha=lambda a:sha256(a.read_bytes()).hexdigest()
assert sha(d/'paired_failure-plan.md')=='0bdc927d78c0f9df274ce8c648c0317561f5aabbcbbdf8af730b44c46af4f013'
f=np.load(d/'radial.npz');s=f['src'];y=f['y'];R=f['a'][3,:,0].astype(float);b=np.load(e/'explicit-sketchy_1.npz');w=np.load(e/'compare-sketchy_1.npz')
for r in [b,w]:np.testing.assert_array_equal(r['source_id'],s);np.testing.assert_array_equal(r['class_id'],y)
B=b['explicit_b1'][:,0].astype(float);W=w['raw'][:,0].astype(float);i,j=np.load(d/'reciprocal.npz')['pairs'][:,:2].T
assert (s[i]==s[j]).all() and (i<j).all() and len(set(zip(i,j)))==int((np.bincount(s)**2).sum()-len(s))//2==35852
blank=np.load(d/'redraw_sort.npz')['blank'];r=np.arange(len(y));a=np.load(d/'redraw_peak.npz');assert a['code']==sha(p.with_name('redraw_peak.py'))
x=a['x'].astype(float);v=x[r,:,y];x[r,:,y]=-np.inf;first=x[:,0].argmax(1);boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
win=v>x.max(2);bad=~win.any(1);assert bad.sum()==2032
for z in (b,w):np.testing.assert_array_equal(z['query_index'],np.arange(len(y)))
print('hard',bad.sum(),'sources',len(np.unique(s[bad])))
def stat(tag,u,c,wt):
    num=np.bincount(c,u*wt,minlength=25);den=np.bincount(c,wt,minlength=25);n=boot@den;assert n.min()>0
    ci=np.quantile(100*(boot@num)/n,[.025,.975]);print(tag,'%.5f [%.5f, %.5f] %d/%d'%(100*num.sum()/den.sum(),*ci,(num>0).sum(),(den>0).sum()))
for key,q in [('R',R),('B1',B),('W0',W)]:
    stat(key+' hard AP',q,y,bad.astype(float));stat(key+' loss',bad*(1-q),y,np.ones(len(y)))
stat('W0-R hard',W-R,y,bad.astype(float))
l=np.r_[i,j];h=np.r_[j,i];allpairs=bad[l]&win[h,-1]
for tag,mask in [('eligible',allpairs),('flat',allpairs&(blank[l]==blank[h])),('always',allpairs&win[h].all(1))]:
    low=l[mask];good=h[mask];c=y[low];wt=1/np.bincount(s[low])[s[low]]
    print(tag,'pairs sources hard drawings',len(low),len(np.unique(s[low])),len(np.unique(low)))
    dR,dB,dW=[q[good]-q[low] for q in (R,B,W)]
    for k,val in [('R',dR),('B1',dB),('W0',dW),('B1-half',dB-dR/2),('W0-half',dW-dR/2),('B1-R',dB-dR),('W0-R',dW-dR)]:stat(k,val,c,wt)
