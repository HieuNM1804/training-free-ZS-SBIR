from audit import *
rows=[['ext','top1','group','n','AP','loss_pts','lo','hi','frac_total','within_group']]
for k in (0,1):
 z=np.load(A/f'rival{k}.npz');L=np.load(A.parent/f'P460/logs{k}.npz');v=np.load(A.parent/f'P376/{k}.npz');r=np.load(A.parent/f'P458/rank{k}.npz');y=z['y'];I=np.arange(len(y));p=L['p'];D=100*v['scores'][:,k,0].astype(float);rank=r['res'][I,y,0];x=z['x'];w=z['g'][x[:,0].astype(int)]
 assert all(np.array_equal(y,f['y'])for f in (L,v,r)) and z['qsha']==L['qsha'];assert (w!=y).all()
 T=np.array([np.unique(L['w'][y==j]).item()for j in range(p.shape[1])]);has=(T[y]>=0)&(T[w]>=0);win=(p[I,y]>p[I,w])&has;lose=(p[I,y]<p[I,w])&has
 assert not (has&~(win|lose)).any()
 for name,b in [('wrong',x[:,2]==0),('right',x[:,2]>0)]:
  joint=0
  for g,m in [('missing',~has),('lose',lose),('win32',win&(rank<=32)),('win512',win&(rank>32)&(rank<=512)),('deep',win&(rank>512)),('win',win),('total',b)]:
   e=b&m;d=(100-D)*e;row=[k+1,name,g,int(e.sum()),D[e].mean(),*ci(d,y)[:3],d.sum()/(100-D).sum(),d.sum()/(100-D[b]).sum()];rows.append(row)
   if g not in ['win','total']:joint+=d.mean()
   print(*row[:4],np.round(row[4:],3))
  assert abs(joint-((100-D)*b).mean())<1e-9
table(A/'loss.csv',rows)
