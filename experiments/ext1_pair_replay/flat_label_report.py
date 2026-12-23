from pathlib import Path
import numpy as np,hashlib
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(d/'flat_label-plan.md')=='88dc4865b45fd39e2cc371b276378e3cbbd98413e2be4979395a22487d463346'
r=np.load(d/'flat_label.npz');z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')
assert r['code']==sha(here.with_name('flat_label.py')) and r['cache']==np.load(d/'partition_ap.npz')['cache']
y=z['class_id'];s=z['source_id'];assert np.array_equal(s,r['ids']) and np.array_equal(y,r['cls'])
print(sha(d/'flat_label.npz'),r['gpu'])
q,f,u,eu,ef,sf,fn,qn=r['x'].T
i,j,_,_=np.load(d/'reciprocal.npz')['pairs'].T;blank=np.load(d/'blank_path.npz')['blank']
assert len(i)==35852 and (s[i]==s[j]).all()
a,b,w,t,*_=np.load(d/'partition_ap.npz')['proxy'].T;effect=(b-a+t-w)*50
W=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(k,h,ids,cls,den=None):
    _,idx=np.unique(ids,return_inverse=True);m=1/np.bincount(idx)[idx]
    n=np.bincount(cls,weights=h*m,minlength=25);v=np.bincount(cls,weights=m if den is None else m*den,minlength=25)
    print(k,'%.7f [%.7f, %.7f] pos %d/25'%(n.sum()/v.sum(),*np.quantile((W@n)/(W@v),[.025,.975]),(n>0).sum()))
for k,h in [('Q',q),('F',f),('U',u),('common',ef-eu),('class',sf-ef),('own',f-sf)]:show(k,h,s,y)
for mask in [i!=j,blank[i]==blank[j]]:
    l=i[mask];h=j[mask];print('pairs sources',len(l),len(np.unique(s[l])))
    for k,F,Q in [('raw',f,q),('fix F',fn,q),('fix both',fn,qn)]:
        x=Q[l]-Q[h];v=F[l]-F[h];args=s[l],y[l]
        show(k+' dF',v*np.sign(x),*args);show('slope',x*v,*args,x*x);show('delta AP',(effect[l]-effect[h])*np.sign(v),*args)
