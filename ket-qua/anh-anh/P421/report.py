from audit import *
rows=[['ext','group','rule','total','eligible','pairs','acc','lo','hi','vote_adv','lo_d','hi_d']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}');ix=m['indices'];a=np.load(A.parent/f'P302/{k}.npz');q=np.load(A.parent/f'P376/{k}.npz');r=q['ranks'][ix];assert np.array_equal(a['y'][ix],y) and np.array_equal(q['y'][ix],y)
 ids=z['ids'];s=z['s'];assert np.isfinite(s).all() and s.shape==(len(y),4,16) and np.array_equal(ids,np.load(A.parent/f'P394/{k}.npz')['ids'])
 ap=a['ap'][:,ids,y[:,None]].astype(float);v=ap[:,:,::2]-ap[:,:,1::2];target=(v>0).all(0).astype(int)-(v<0).all(0).astype(int);known=target!=0;counts=known.sum(1)
 acc=50*(1+np.sign(s)*target[:,None]);acc=(acc*known[:,None]).sum(2)/counts[:,None].clip(min=1)
 for tag,g in [('low',(r>32).all(1)),('deep',(r>512).all(1)),('all',y>=0)]:
  J=g&(counts>0);assert J.any()
  for j,nm in enumerate(['vote','DD','avg','shuffle']):
   u=acc[J,j];yy=y[J];row=[k+1,tag,nm,int(g.sum()),J.sum(),counts[J].sum(),*ci(u,yy)[:3],*ci(acc[J,0]-u,yy)[:3]];rows.append(row);print(*row[:6],np.round(row[6:],4))
table(A/'accuracy.csv',rows)
