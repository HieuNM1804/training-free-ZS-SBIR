from audit import A,read,ci,table,np
rows=[['split','mode','depth','term','points','lo','hi']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');r=np.load(A.parent/f'P361/{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}')
 assert np.array_equal(y,z['y']) and np.array_equal(y,r['y'])
 assert np.allclose(z['loss'][:,0,k],r['loss'][:,0],rtol=0,atol=1e-9)
 assert z['loss'].min()>=0 and z['loss'].sum(-1).max()<1.000001
 L=z['loss']*100;win=(r['margin']>0).mean(1);C=len(set(y))
 s=np.random.default_rng(42).integers(C,size=(10000,C))
 def est(v):
  sums=np.bincount(y,weights=v);return np.r_[v.sum(),sums[s].sum(1)]
 def rec(mode,depth,term,vs):
  lo,hi=np.percentile(vs[1:],[2.5,97.5]);rows.append([k+1,mode,depth,term,vs[0],lo,hi])
  if mode=='KD': print(k+1,depth,term,np.round([vs[0],lo,hi],3))
 for m0,mode in enumerate(['KD','dot']):
  stats=[]
  for j,depth in enumerate(['all','200']):
   v=L[:,m0,j];tot=est(v.sum(1));empty=est(v[:,-1]);lose=est((v[:,:-1]*win).sum(1));beat=tot-empty-lose;den=est(np.ones(len(y)))
   values=[100-tot/den,empty/den,lose/den,beat/den,100*lose/tot,100*lose/(tot-empty)]
   stats.append(values)
  for tag,vs in zip(['all','200','200-all'],[*stats,np.subtract(stats[1],stats[0])]):
   for term,v in zip(['AP','empty','losing','winning','share','assigned_share'],vs):rec(mode,tag,term,v)
 print('common_top200',z['overlap'].mean())
table(A/'depth.csv',rows)
