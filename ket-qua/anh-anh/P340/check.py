from audit import *
import itertools
exec((A/'report.py').read_text(encoding='utf-8-sig').split('rows=[')[0])
rows=[['split','selection','sign','n','pairs','ok']]
for k in (0,1):
 a=np.load(A.parent/f'P301/{k}.npz');z=np.load(A.parent/f'P302/{k}.npz');r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];i=np.flatnonzero(r>512);w=set(a['w']);ok=np.array([j not in w for j in range(32875)]);ap=z['ap']
 for tag,b in [('first',i[:200]),('sample',np.random.default_rng(42).choice(i,200,replace=False))]:
  y=a['y'][b];h=a['h'][b];rank=[{u:j for j,u in enumerate(t) if u not in w} for t in h]
  for sg in [1,-1]:
   obs=count(h,y,ap,ok,sg);ref=np.zeros_like(obs)
   for l,j in itertools.combinations(range(len(y)),2):
    if y[l]==y[j]:continue
    for u,v in itertools.combinations(rank[l].keys() & rank[j].keys(),2):
     d=np.sign(ap[:,u,y[l]]-ap[:,v,y[l]]);f=np.sign(ap[:,u,y[j]]-ap[:,v,y[j]])
     if not (d[0]*d[1]==sg and np.array_equal(f,-d)):continue
     x=int(d[0])*(rank[l][v]-rank[l][u]);q=int(f[0])*(rank[j][v]-rank[j][u]);s=int(np.sign(x+q))+1
     for t,m,p in [(l,j,x),(j,l,q)]:ref[t,y[m]]+=[1,s,int(p>0),int(min(x,q)>0),int(x+q==0)]
   assert np.array_equal(ref,obs);rows.append([k+1,tag,sg,len(b),obs[:,:,0].sum(),True]);print(rows[-1])
table(A/'check.csv',rows)
