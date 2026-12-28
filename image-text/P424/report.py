from audit import *
rows=[['split','rule','band','eligible','covered','pairs','classes','own','swap','delta','jl','jh','bl','bh','max_weight']]
for k in (0,1):
 q,l,s=[np.load(A.parent/f'P{p}/{k}.npz')for p in (301,302,376)];r=s['ranks'];y=s['y'];h=q['h'];w=q['w'][y];n=len(y)
 assert all(np.array_equal(y,t['y'])for t in (q,l)) and np.array_equal(w,s['w']);low=(r>32).all(1);deep=(r>512).all(1);assert not (h[low]==w[low,None]).any()
 groups={}
 for j in np.flatnonzero(low):groups.setdefault((int(h[j,0]),bool(deep[j])),[]).append(j)
 def pairs(ids):
  a,b=np.triu_indices(len(ids),1);u=np.array(ids)[a];v=np.array(ids)[b];ok=(y[u]!=y[v])&~(h[u]==w[v,None]).any(1)&~(h[v]==w[u,None]).any(1);return np.stack([u[ok],v[ok]])
 i,j=np.concatenate([pairs(v)for v in groups.values() if len(v)>1],1);assert np.all(h[i,0]==h[j,0]) and np.all(deep[i]==deep[j]);
 def target(source,dest):
  a=l['ap'][:,h[source],y[dest,None]];return np.take_along_axis(a[::-1],a.argmax(2)[...,None],axis=2)[:,:,0].astype(float).mean(0)*100
 own=(target(i,i)+target(j,j))/2;swap=(target(j,i)+target(i,j))/2
 assert np.allclose(own,l['x'][:,np.stack([i,j]),3].astype(float).mean((0,1))*100,atol=1e-4)
 z=np.load(A/f'{k}.npz');confidence=z['prob'].astype(float)
 assert np.array_equal(z['h'],h[:,0]) and np.all((0<confidence)&(confidence<=1))
 assert len(i)==[4000,4179][k]
 ratio=np.maximum(confidence[i]/confidence[j],confidence[j]/confidence[i]);valid=ratio<=1.05
 def uniform(src,dst):return l['ap'][:,h[src,1:],y[dst,None]].astype(float).mean((0,2))*100
 own0,swap0=own,swap
 for rule,own,swap in [('oracle',own0,swap0),('uniform',(uniform(i,i)+uniform(j,j))/2,(uniform(i,j)+uniform(j,i))/2)]:
  for tag,ok in [('both',low),('mid',low&~deep),('deep',deep)]:
   m=ok[i]&valid;covered=np.unique(np.r_[i[m],j[m]]);ids,a=np.unique(y[covered],return_inverse=True);c=len(ids);edge=np.searchsorted(ids,y[i[m]])*c+np.searchsorted(ids,y[j[m]]);d=own[m]-swap[m];
   def square(v):return np.bincount(edge,weights=v,minlength=c*c).reshape(c,c)
   cnt=square(None);val=square(d);avg=d.mean()
   def boot(b):return ((b@val)*b).sum(1)/((b@cnt)*b).sum(1)
   leave=boot(1-np.eye(c));se=leave.std()*np.sqrt(c-1);b=boot(np.random.default_rng(42).exponential(size=(10000,c)))
   row=[k+1,rule,tag,ok.sum(),len(covered),m.sum(),c,own[m].mean(),swap[m].mean(),avg,avg-1.96*se,avg+1.96*se,*np.percentile(b,[2.5,97.5]),(cnt+cnt.T).max()/len(d)];print(*row[:7],np.round(row[7:],4));rows.append(row)
table(A/'matched.csv',rows)
