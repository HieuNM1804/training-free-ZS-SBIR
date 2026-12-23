from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay';sha=lambda t:hashlib.sha256(t.read_bytes()).hexdigest()
assert sha(d/'omission-plan.md')=='ef6feb4058d6219ed85d85bc61fec6143817220d1a80ed41383559b00baed5ac'
a=np.load(d/'omission.npz');b=np.load(d/'single_ray.npz');x=a['x'].astype(float);z=b['x']*100;y=np.load(d/'word_collision.npz')['y'];I=np.arange(len(y))
assert a['cache']==b['cache'] and a['code']==sha(p.with_name('omission.py')) and x.shape==(14179,4,49) and np.isfinite(x).all() and a['err']<1e-8
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(key,v,h=y>=0):
 n=np.bincount(y[h],minlength=25);t=np.bincount(y[h],v[h],minlength=25);ci=np.quantile((w@t)/(w@n),[.025,.975]);print(key,n.sum(),'%.6f [%.6f %.6f] %d/%d'%(v[h].mean(),*ci,(t>0).sum(),(n>0).sum()))
R,A,E,L=x.transpose(1,0,2);L=L*100;C=np.load(d/'ray_angle.npz')['x'][:,49:];fix=z[:,49:98];ap=z[:,147:196]
assert sha(d/'match_bias-plan.md')=='8a7272dfe28505e2566047b1dbb006fc72037e8cd9f2705eb674554c22684b7f'
i,j=np.triu_indices(49,k=1);allres=[]
for start in range(0,len(y),256):
 sl=slice(start,start+256);diff=lambda t:t[sl,i]-t[sl,j]
 g=(E[sl,i]>0)&(E[sl,j]>0);a=abs(diff(C))<=.01;b=abs(diff(fix))<=.1
 masks=[g,g&a,g&b,g&a&b,(E[sl,i]==0)&(E[sl,j]==0),(E[sl,i]>0)^(E[sl,j]>0)]
 vals=[]
 for mask in masks:
    n=mask.sum(1);vals.append(n)
    for t in [A,E]:
        s=np.sign(diff(t))*mask
        for v in [-L,ap,fix,C]:vals.append((s*diff(v)).sum(1)/np.maximum(n,1))
 allres.append(np.stack(vals,1))
v=np.concatenate(allres).reshape(len(y),6,9);common=v[:,3,0]>0
for k in range(6):
 h=common if k<4 else v[:,k,0]>0
 print('group',k,int(v[h,k,0].sum()),np.round(v[h,k,1:].mean(0),5));show('reduction',v[:,k,1],h);show('AP',v[:,k,2],h)
for k in range(3):show('matched vs '+str(k),v[:,3,1]-v[:,k,1],common)
l=fix.argmax(1);g=ap.argmax(1);print('different',sum(l!=g))
for tag,t in [('attention',A),('edge',E>0),('cos',C),('new',L)]:print(tag,t[I,l].mean(),t[I,g].mean())