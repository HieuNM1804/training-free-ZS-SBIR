from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay';e=d.parent/'fixed-prefix-routing/results'
sha=lambda a:sha256(a.read_bytes()).hexdigest()
assert sha(d/'radial_pair-plan.md')=='e0a145c2208e59128d0bd2d1b2bd5af5995096cb26c87690ab5fc2a58ed8404d'
f=np.load(d/'radial.npz');s=f['src'];y=f['y'];R=f['a'][3,:,0].astype(float);b=np.load(e/'explicit-sketchy_1.npz');w=np.load(e/'compare-sketchy_1.npz')
for r in [b,w]:np.testing.assert_array_equal(r['source_id'],s);np.testing.assert_array_equal(r['class_id'],y)
B=b['explicit_b1'][:,0].astype(float);W=w['raw'][:,0].astype(float);i,j=np.load(d/'reciprocal.npz')['pairs'][:,:2].T
assert (s[i]==s[j]).all() and (i<j).all() and len(set(zip(i,j)))==int((np.bincount(s)**2).sum()-len(s))//2==35852
blank=np.load(d/'redraw_sort.npz')['blank'];r=np.arange(len(y));a=np.load(d/'redraw_peak.npz');assert a['code']==sha(p.with_name('redraw_peak.py'))
x=a['x'].astype(float);v=x[r,:,y];x[r,:,y]=-np.inf;first=x[:,0].argmax(1);boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
for mask in (i<j,blank[i]==blank[j]):
 l=i[mask];h=j[mask];c=y[l];wt=1/np.bincount(s[l])[s[l]];print(len(l),len(np.unique(s[l])))
 def diff(u):return u[l]-u[h]
 def ratio(tag,u,z=1):
    t=np.bincount(c,u*wt);n=np.bincount(c,z*wt);print(tag,round(t.sum()/n.sum(),5),np.quantile((boot@t)/(boot@n),[.025,.975]))
 D=diff(R);ratio('absolute AP gap',100*abs(D))
 for k,T in [('B',B),('W',W)]:
    E=diff(T);ratio('agree '+k,.5*(1+np.sign(D*E)));print('corr',k,round(np.sum(wt*D*E)/np.sqrt(np.sum(wt*D*D)*np.sum(wt*E*E)),5))
 for tag,t in [('free',v-x.max(2)),('fixed',v-x[r,:,first])]:
    for k,H in [('R',D),('B',diff(B)),('both',(D+diff(B))/2)]:
        z=diff(t)*H[:,None];mlp=z[:,4]-z[:,3]+z[:,2]-z[:,1];end=z[:,4];att=end-z[:,0]-mlp
        for part,q in [('early',z[:,0]),('mlp',mlp),('att',att)]:ratio(tag+k+part,q,end)
