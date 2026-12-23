from pathlib import Path
import numpy as np,hashlib
d=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay'
assert hashlib.sha256((d/'redraw_spread-plan.md').read_bytes()).hexdigest()=='dd5509fed0d70173a3ffa485c3f312cc6d65c9f42329bd4b4103962514a5e2d8'
z=np.load(d/'word_collision.npz');s=z['src'];v=np.load(d/'omit.npz');m=(~v['flat']).astype(int);a=np.indices((7,7)).reshape(2,49).T;n=m.sum(1);r=n*(m@(a*a).sum(1))-((m@a)**2).sum(1)
f,g,x=100*(1-np.load(d/'gram_common.npz')['x'].sum(2));diff=abs(f-100*v['x'][:,0,0]);print(diff.max(),diff.mean());assert diff.max()<.006 and diff.mean()<.00003
i,j,_,_=np.load(d/'reciprocal.npz')['pairs'].T;assert (s[i]==s[j]).all();b=(n[i]==n[j])&(r[i]!=r[j]);i,j=i[b],j[b];u,t,h=np.unique(s[i],return_inverse=True,return_counts=True);c=z['gl'][u];print(len(i),len(u),len(set(c)))
A=np.stack([x-g,g-f,x-2*g+f,abs(x-g)],1);D=np.zeros((25,4));np.add.at(D,c[t],(A[i]-A[j])*np.sign(r[i]-r[j])[:,None]/h[t,None]);w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);print(np.round(np.vstack([D.sum(0)/len(u),np.quantile((w@D)/(w@np.bincount(c,minlength=25))[:,None],[.025,.975],0)]),5))

