from audit import *
rows=[['split','group','method','n','auc','delta','lo','hi','wins','C','gain','loss']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');p=np.load(A.parent/f'P422/{k}.npz');q=np.load(A.parent/f'P301/{k}.npz');r=np.load(A.parent/f'P376/{k}.npz')['ranks'];ix=z['ix'];y=z['y'];h=z['h'];s=z['auc'].astype(float)*100;g=z['split'];c=len(g)
 assert np.array_equal(ix,np.flatnonzero((r>32).all(1))) and np.array_equal(ix,p['ix']) and np.array_equal(y,p['y']) and np.array_equal(h,q['h'][ix]) and np.array_equal(z['group'],p['g'])
 assert (np.diag(g)==-1).all() and all(((g==j).sum(1)==(c-1)//2).all() for j in (0,1))
 assert np.isfinite(s).all() and not z['checks'][:,4].any()
 print('controls',k+1,z['checks'][:,2].sum(),z['checks'][:,3:].max(0))
 def at(m,i):return np.take_along_axis(m,i[...,None],-1)[...,0].mean((0,1))
 idx=s.argmax(-1);x=at(s[::-1,::-1],idx);same=at(s[::-1],idx);top=s[:,:,:,0].mean((0,1));u=s.mean((0,1,3));pick=h[None,:,:]==p['w'][:,:,None];assert (pick.sum(2)==1).all();ref=at(s[::-1],np.repeat(pick.argmax(2)[:,None],2,1))
 for tag,m in [('all',y>=0),('deep',(r[ix]>512).all(1))]:
  for name,v,b in [('transfer-top',x,top),('transfer-mean',x,u),('transfer-same',x,same),('APchoice-top',ref,top)]:
   line=[k+1,tag,name,int(m.sum()),v[m].mean(),*ci((v-b)[m],y[m])];rows.append(line);print(*line[:4],np.round(line[4:8],5))
table(A/'transfer.csv',rows)
