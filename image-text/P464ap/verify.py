from audit import *
import torch as t,textwrap
# Execute the registered ub routine on synthetic score paths on CPU only.
src=(A/'factor.py').read_text();s=src[src.index(' def count'):src.index(' x0=C')];exec(textwrap.dedent(s));t.set_num_threads(1)
rng=np.random.default_rng(42);eps=1e-12;checked=0;mx=0
for n in (6,9,13,20):
 N=n
 for rep in range(35):
  y=rng.random(n)<.4;y[0]=True;y[1]=False;K=int(y.sum());same=t.tensor(y[None]);rr=t.arange(1,K+1)[None];npos=same.sum(1);valid=rr<=npos[:,None]
  a,b=rng.integers(-9,10,(2,n)).astype(float);d=b-a
  # Every pairwise intersection and one point strictly inside each ranking cell.
  roots=sorted({0.,1.}|{(a[j]-a[i])/(d[i]-d[j]) for i in range(n) for j in range(i) if d[i]!=d[j] and 0<(a[j]-a[i])/(d[i]-d[j])<1})
  pts=np.array(roots+[(x+z)/2 for x,z in zip(roots,roots[1:])]);v=a+pts[:,None]*d
  for k,cut in [(0,n),(1,1),(1,n//2),(1,n-1)]:
   top=0.
   for h in range(16):
    x=a+d*h/16;z=a+d*(h+1)/16
    top=max(top,float(ub(t.tensor(np.minimum(x,z)[None]),t.tensor(np.maximum(x,z)[None]))))
   for tie in [np.arange(n),-np.arange(n)]:
    hits=y[np.lexsort((np.broadcast_to(tie,v.shape),-v))[:,:cut]]
    ap=((hits.cumsum(1)/np.arange(1,cut+1))*hits).sum(1)/np.maximum(1,hits.sum(1));assert ap.max()<=top+1e-11;checked+=len(pts);mx=max(mx,float(ap.max()-top))
for k in [0,1]:
 v=np.load(A/f'ap{k}.npz')['x'];print('real',k,len(v),'violations',(v[:,:3].max(1)>v[:,3]+1e-12).sum())
print('synthetic',checked,mx)
