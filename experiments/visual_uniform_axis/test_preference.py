"""Source-level positive, negative, null and degenerate controls."""
from preference import analyze,project,np
rng=np.random.default_rng(42)
g=np.repeat(np.arange(2500),5);y=g//100;n=len(y);names=np.arange(n).astype(str)
U,V=rng.normal(size=(2,n,2));s,r=rng.uniform(.1,.96,(2,n))
h=rng.uniform(.01,.4,(2500,2))*rng.choice([-1.,1.],size=(2500,2))
H=h[g];a=np.sqrt(1-s*s);b=np.sqrt(1-r*r)
B=a[:,None]*H+s[:,None]*U;D=a[:,None]*H+s[:,None]*V
R=b[:,None]*H+r[:,None]*U;S=b[:,None]*H+r[:,None]*V
v,t,e=project(B,D,U,V)
assert np.array_equal(v,np.sign(H[:,1])) and np.max(abs(s-t))<1e-11 and max(e)<1e-11
M=np.stack([B,D,R,S,U,V],axis=1);W=v[:,None]*np.array([1.,4.]);i=rng.permutation(n)
for k in (-1,0,1):
 z=analyze(names[i],g[i],y[i],M[i],k*W[i]);print(k,z['means'],z['passed'])
 assert z['passed']==[k==1]*2 and z['n']==10000 and np.allclose(z['means'][:2],[k,k*4])
assert not project(B,B,U,U)[0].any()
print('OK',len(v),'predicted signs, shuffled groups')
