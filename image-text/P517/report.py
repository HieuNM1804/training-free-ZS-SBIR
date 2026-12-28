from audit import *
rows=[['ext','method','full','gain','lo','hi','unmatched_perfect','n','wins']]
for k in (0,1):
 a=np.load(A.parent/f'P516/terms{k}.npz');b=np.load(A.parent/f'P376/{k}.npz');y=b['y'];ix=a['idx'];s=a['scores'][:,:,k].astype(float)*100;dd=100*b['scores'][:,k,0].astype(float);dd[ix]=s[:,0];mask=np.ones(len(y),bool);mask[ix]=False
 for name,cols in [('rm1',[2]),('common',[1]),('all',[1,2,3,4])]:
  best=dd.copy();best[ix]=np.maximum(dd[ix],s[:,cols].max(1));chg=best-dd;row=[k+1,name,best.mean(),*ci(chg,y)[:3],np.where(mask,100,best).mean(),len(ix),int((chg>0).sum())];rows.append(row);print(name,np.round(row[2:],3))
table(A/'bounds.csv',rows)
