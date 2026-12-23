from pathlib import Path
import numpy as np,hashlib
d=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay'
assert hashlib.sha256((d/'redraw_change-plan.md').read_bytes()).hexdigest()=='9b82ff7d683c9e9bc7ad4082ab2f5f89872b5e05584b394aa5549837e1032279'
z=np.load(d/'word_collision.npz');X=np.load(d/'gram_common.npz')['x'];u,j,n=np.unique(z['src'],return_inverse=True,return_counts=True);k=z['gl'][u];assert np.array_equal(k[j],z['y']);w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def norm(a):return (a*a).sum(1)
def part(t):
 a=np.zeros((len(n),25));np.add.at(a,j,t);q=np.bincount(j,weights=norm(t));m=a/n[:,None];out=[]
 for h in range(25):
  b=(k==h)&(n>1);N=b.sum();A=(q[b]/n[b]).mean();B=((norm(a[b])-q[b])/(n[b]*(n[b]-1))).mean();C=(norm(m[b].sum(0,keepdims=True))[0]-norm(m[b]).sum())/(N*(N-1));out.append([C,B-C,A-B,A])
 r=np.array(out);np.testing.assert_allclose(r[:,:3].sum(1),r[:,3]);v=np.vstack([r.mean(0),w@r]);p=100*v[:,:3]/v[:,3:];print(np.round(np.vstack([p[0],np.quantile(p[1:],[.025,.975],axis=0)]),3))
print('sources',sum(n>1),'class source redraw')
for label,(f,g,a) in [('cost',X),('distribution',X/X.sum(2,keepdims=True))]:
 for name,t in [('F-g',f-g),('g-A',g-a)]:
  print(label,name);part(t)
