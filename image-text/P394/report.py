from audit import *
rows=[['ext','group','role','eligible','n','auc','lo','hi','paired_minus_role','lo_d','hi_d']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}');ix=m['indices'];a=np.load(A.parent/f'P302/{k}.npz');q=np.load(A.parent/f'P376/{k}.npz');r=q['ranks'][ix,0];assert np.array_equal(a['y'][ix],y) and np.array_equal(q['y'][ix],y)
 ids=z['ids'];s=z['s'];assert np.isfinite(s).all() and s.shape==(len(y),4,16)
 ap=a['ap'][:,ids,y[:,None]].astype(float);v=ap[:,:,::2]-ap[:,:,1::2];win=(v>0).all(0);loss=(v<0).all(0);pairs=win[:,:,None]&loss[:,None,:];den=pairs.sum((1,2));ok=den>0
 d=s[:,:,:,None]-s[:,:,None,:];auc=100*((d>0)+.5*(d==0))*pairs[:,None];auc=auc.sum((2,3))/np.maximum(1,den[:,None]);assert np.isfinite(auc).all()
 for tag,g in [('deep',r>512),('all',y>=0)]:
  J=g&ok;assert J.any()
  for j,nm in enumerate(['local','raw','text','shuffle']):
   u=auc[J,j];yy=y[J];row=[k+1,tag,nm,J.sum(),g.sum(),*ci(u,yy)[:3],*ci(auc[J,0]-u,yy)[:3]];rows.append(row);print(*row[:3],np.round(row[3:],4))
table(A/'auc.csv',rows)
