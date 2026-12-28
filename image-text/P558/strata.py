from audit import *
out=[['ext','stratum','n','DD','difference','contribution','gain','loss','top1_wins','top1_losses']]
for k in (0,1):
 a=np.load(A/f'terms{k}.npz');z=np.load(A.parent/f'P376/{k}.npz');j=a['idx'];assert np.array_equal(z['y'][j],a['y']) and str(z['psha'])==str(a['psha'])
 ranks=z['ranks'][j,0];m=a['scores'].astype(float);b=m[:,0,0]*100;d=m[:,0,1]*100-b;t=m[:,2,1]-m[:,2,0]
 for tag,idx in [('first',ranks==1),('2-32',(ranks>=2)&(ranks<=32)),('33-512',(ranks>32)&(ranks<=512)),('deep',ranks>512),('absent',ranks==0),('DD_hit',m[:,2,0]==1),('DD_miss',m[:,2,0]==0)]:
  row=[k+1,tag,idx.sum(),b[idx].mean(),d[idx].mean(),(idx*d).mean(),np.maximum(idx*d,0).mean(),np.minimum(idx*d,0).mean(),(idx&(t>0)).sum(),(idx&(t<0)).sum()];out.append(row);print(k+1,tag,np.round(row[2:],4))
 assert sum(q[2] for q in out[-7:-2])==len(j) and np.isclose(sum(q[5]for q in out[-7:-2]),d.mean());print('evaluator subset',a['checks'])
table(A/'strata.csv',out)
