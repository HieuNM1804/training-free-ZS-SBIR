from audit import *
rows=[['split','rule','band','eligible','covered','pairs','classes','own','swap','delta','jl','jh','bl','bh','max_weight']]
summary=[['split','band','method','AP','vs_second','lo','hi']]
for k in (0,1):
 q,l,s=[np.load(A.parent/f'P{p}/{k}.npz')for p in (301,302,376)];r=s['ranks'];y=s['y'];h=q['h'];w=q['w'][y];n=len(y)
 assert all(np.array_equal(y,t['y'])for t in (q,l)) and np.array_equal(w,s['w']);low=(r>32).all(1);deep=(r>512).all(1);assert not (h[low]==w[low,None]).any()
 groups={}
 for j in np.flatnonzero(low):groups.setdefault((int(h[j,0]),bool(deep[j])),[]).append(j)
 def pairs(ids):
  a,b=np.triu_indices(len(ids),1);u=np.array(ids)[a];v=np.array(ids)[b];ok=(y[u]!=y[v])&~(h[u]==w[v,None]).any(1)&~(h[v]==w[u,None]).any(1);return np.stack([u[ok],v[ok]])
 i,j=np.concatenate([pairs(v)for v in groups.values() if len(v)>1],1);assert np.all(h[i,0]==h[j,0]) and np.all(deep[i]==deep[j]);
 z=np.load(A/f'{k}.npz');assert z['gridsha']==s['gridsha'];p=z['pick'].astype(int);q0=h;h=z['h'].astype(int);assert h.shape==q0.shape and p.min()>0 and p.max()<32
 ix=np.unique(np.r_[i,j]);diff=(q0!=h);print('Ext',k+1,'different orders, sets, first, paired sets',diff.any(1).sum(),(np.sort(q0)!=np.sort(h)).any(1).sum(),diff[:,0].sum(),(np.sort(q0[ix])!=np.sort(h[ix])).any(1).sum())
 assert np.array_equal(h[i,0],h[j,0]) and not (h[ix]==w[ix,None]).any()
 assert not (h[i]==w[j,None]).any() and not (h[j]==w[i,None]).any()
 def target(src,dst):
  a=l['ap'][:,h[src],y[dst,None]].astype(float).mean(0)*100
  u=a[:,1:].mean(1);second=a[:,1];angle,far,near=np.take_along_axis(a,p[src],axis=1).T
  return np.stack([a[:,0],second,u,angle,far,near,angle-u,angle-second,angle-far])
 rules=['first','second','uniform','angle','far','near','angle-uniform','angle-second','angle-far']
 keep=(target(i,i)+target(j,j))/2;change=(target(j,i)+target(i,j))/2
 assert np.array_equal(keep[0],change[0]) and len(i)==[4000,4179][k]
 allscores=target(np.arange(n),np.arange(n))
 for tag,mask in [('all',np.ones(n,bool)),('low',low)]:
  for method,v in zip(rules[:6],allscores[:6]):summary.append([k+1,tag,method,v[mask].mean(),*ci((v-allscores[1])[mask],y[mask])[:3]])
  print(tag,np.round(allscores[:6,mask].mean(1),3))
 for rule,own,swap in zip(rules,keep,change):
  for tag,ok in [('both',low),('mid',low&~deep),('deep',deep)]:
   m=ok[i];covered=np.unique(np.r_[i[m],j[m]]);ids,a=np.unique(y[covered],return_inverse=True);c=len(ids);edge=np.searchsorted(ids,y[i[m]])*c+np.searchsorted(ids,y[j[m]]);d=own[m]-swap[m];
   def square(v):return np.bincount(edge,weights=v,minlength=c*c).reshape(c,c)
   cnt=square(None);val=square(d);avg=d.mean()
   def boot(b):return ((b@val)*b).sum(1)/((b@cnt)*b).sum(1)
   leave=boot(1-np.eye(c));se=leave.std()*np.sqrt(c-1);b=boot(np.random.default_rng(42).exponential(size=(10000,c)))
   row=[k+1,rule,tag,ok.sum(),len(covered),m.sum(),c,own[m].mean(),swap[m].mean(),avg,avg-1.96*se,avg+1.96*se,*np.percentile(b,[2.5,97.5]),(cnt+cnt.T).max()/len(d)];rows.append(row)
   if tag=="both":print(k+1,rule,len(covered),m.sum(),np.round(row[7:14],4))
table(A/'matched.csv',rows)

table(A/'single.csv',summary)
