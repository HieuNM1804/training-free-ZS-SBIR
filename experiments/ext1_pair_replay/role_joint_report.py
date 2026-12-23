"""Paired query outcomes after ranking. Restrict the null to each original photo."""
from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_joint-plan.md')=='9adeac3603183d37b98610bf5c18aff74411fc3959e9917ada31572be11f1220'
f=np.load(d/'refine_audit.npz');r=np.load(d/'radial.npz');n=np.load(d/'native_support.npz')
for k,t in [(f,'refine_audit'),(r,'radial')]:
 assert k['code']==sha(p.with_name(t+'.py'));print(t,sha(d/(t+'.npz')))
assert f['ref']==sha(d/'native_support.npz') and f['ev']==r['evaluator']
s=n['s'];y=n['g'][s];N=np.bincount(s)[s];z=f['candidate']
assert np.array_equal(y,r['y']) and np.array_equal(s,r['src']) and np.unique(s).size==2500
V=r['a'][3].astype(float);W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[.04]*25,5000)])
def m(x):return np.bincount(s,x)[s]/N
def E(x):return W@np.bincount(y,x)/(W@np.bincount(y))
def show(k,x):print(k,round(x[0],6),np.round(np.quantile(x[1:],[.025,.975]),6))
for tag,ref in [('R',V),('h',f['root']),('W0',f['W'])]:
 a=z[:,0]-ref[:,0];A=(a>0).astype(float);pos=np.maximum(a,0)
 alt=np.rint(99*V[:,2]) if tag=='R' else ref[:,4]+.5*ref[:,5]
 print(tag,'count',len(a),int(A.sum()));show('dAP',100*E(a))
 for t in [.5,0.,1.]:
  b=(z[:,4]+t*z[:,5]-alt)/99;B=(b<0).astype(float)
  x=a-m(a);u=b-m(b);rho=E(x*u)/np.sqrt(E(x*x)*E(u*u))
  print('ties',t,'joint count',int((A*B).sum()));show('excess source',100*E(A*B-m(A)*m(B)));show('rho',rho)
  if t==.5:
   for name,v in [('dW',b),('gain',A),('loss',B),('joint',A*B),('null',m(A)*m(B))]:show(name,100*E(v))
   show('excess global',100*(E(A*B)-E(A)*E(B)));show('mass',100*E(pos*B)/E(pos))
