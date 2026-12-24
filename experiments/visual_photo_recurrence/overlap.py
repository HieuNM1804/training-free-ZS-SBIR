from fetch import D,rd,sha
import numpy as np,json
modes=['CLIP','FP','Qproj','P01','Psham'];arrays=[]
for i in [0,1]:
 f=D/f'obs{i}.npz';m=rd(D/f'done{i}.json');assert sha(f.read_bytes())==m['sha'] and m['modes']==modes and m['n']==(7090-i) and m['err']<1e-6
 print(m);arrays.append(dict(np.load(f,allow_pickle=False)))
a,b=arrays;g=a['g'];assert np.array_equal(g,b['g']) and len(g)==17100
cnt=a['counts']+b['counts'];assert cnt.sum()==14179 and len(cnt)==25
L,W=[(a[n]+b[n])/cnt[None,:,None] for n in ('L','W')]
assert not L[:,g,np.arange(len(g))].any() and not W[:,g,np.arange(len(g))].any()
assert not (W>1).any() and (L>=0).all()
A=L.sum(2);print('mAP',100*(1-A@cnt/cnt.sum()))
H=np.empty_like(W)
for k in range(25):H[:,:,g==k]=W[:,:,g==k].mean(2,keepdims=True)
X=np.vstack([np.ones(25),1-np.eye(25),np.random.default_rng(42).multinomial(25,[1/25]*25,size=10000)])
weight=X[:,:,None]*X[:,None,:]*(1-np.eye(25));weight=weight.reshape(len(X),-1);weight/=weight.sum(1)[:,None]
ci=lambda q:dict(mean=q[0],ci=np.percentile(q[26:],[2.5,97.5]).tolist(),loo=[min(q[1:26]),max(q[1:26])])
measure=lambda M:100*(weight@M.reshape(-1))
T={};out={}
for i,n in enumerate(modes):
 for j,m in enumerate(modes):
  raw=measure(L[i]@W[j].T);null=measure(L[i]@H[j].T);t=raw-null;T[i,j]=t
  out[n+'_'+m]=dict(raw=ci(raw),null=ci(null),diff=ci(t),share_pct=ci(100*t/measure(np.broadcast_to(A[i,:,None],(25,25)))))
  if i==j:print(n,out[n+'_'+m])
for i,j in [(0,1),(1,2),(1,3),(1,4),(4,3)]:
 k=modes[i]+'-to-'+modes[j];out[k]=dict(total=ci(T[i,i]-T[j,j]),change_L=ci(T[i,i]-T[j,i]),change_W=ci(T[i,i]-T[i,j]));print(k,out[k])
y=D/'overlap.json';s=json.dumps(out,indent=2).encode()
if y.exists():assert y.read_bytes()==s
else:y.write_bytes(s)
