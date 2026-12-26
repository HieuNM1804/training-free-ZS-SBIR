from overlap import *
from scipy.optimize import linprog
rng=np.random.default_rng(127)
boot=np.random.default_rng(42).multinomial(25,[.04]*25,size=10000)
out={}
for k,G in [('P205',['RFP RL PL BothL','RFP RSpace RScale RShape','RFP RScale RSpace RShape','UFP USpace UScale UShape','UFP UScale USpace UShape','RSpace RFP RShape RScale','USpace UFP UShape UScale','RScale RFP RShape RSpace','UScale UFP UShape USpace']),('P207',['NativeOff NativePOff NativeQOff CLIP'])]:
 data,m,y=load(k)
 for g in G:
  names=g.split()
  def col(i,j):
   a,b=[m['modes'].index(names[x]) for x in (i,j)]
   if [a,b] in m['pairs']:return data[:,m['pairs'].index([a,b]),::2]
   return data[:,m['pairs'].index([b,a]),1::2]
  C=np.stack([col(i,j)for i,j in edges],-1)
  t=C[rng.choice(len(C),60,False)].reshape(-1,12);lo,hi=limit(t)
  for row,l,h in zip(t,lo,hi):
   for sign,bound in [(1,l),(-1,h)]:
    sol=linprog(target*sign,A_eq=A,b_eq=row,method='highs')
    assert sol.success and bound==sign*np.ceil(sol.fun-1e-5)
  def distance(i,j):return col(i,j)+col(j,i)
  dot2=distance(0,3)+distance(1,2)-distance(0,2)-distance(1,3)
  u=distance(0,1);v=distance(2,3)
  assert (dot2%2==0).all() and (abs(dot2)<=2*np.minimum(u,v)).all()
  def agg(x):return np.array([x[y==i].sum(0) for i in range(25)],float)
  def stat(w):return (w@agg(dot2))/(2*np.sqrt((w@agg(u))*(w@agg(v))))
  res=assess(data,m,y,names)
  res['signed']=stat(np.ones(25)).tolist();res['ci95']=np.percentile(stat(boot),[2.5,97.5],axis=0).tolist()
  out[g]=res;print('SIGNED',g,np.round(res['signed'],4),np.round(res['ci95'],4))
(P/'consistency.json').write_text(json.dumps(out,indent=2))
