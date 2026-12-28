from audit import *
rows=[['ext','rule','control','n','rule_ap','control_ap','delta','lo','hi','wins','classes','gain','loss']]
for k in range(2):
 z=np.load(A.parent/f'P539/terms{k}.npz');a=np.load(A.parent/f'P554/terms{k}.npz');y=z['y'];i=np.arange(len(y))
 assert all(np.array_equal(z[key],a[key])for key in ['y','idx','psha','qsha'])
 v=z['scores'][:,k,1:].astype('f8')*100;assert v.shape==(len(y),32)
 for j,label in enumerate(['CLS','DD_KL']):
  picks=a['choice'][:,j];actual=v[i,picks];assert abs(actual-a['scores'][:,k,j+1].astype(float)*100).max()<.01
  alt=np.zeros(len(y))
  for c in np.unique(y):
   ix=np.flatnonzero(y==c);assert len(ix)==40
   alt[ix]=(v[ix]@np.bincount(picks[ix],minlength=32)-actual[ix])/39
  for name,ctrl in [('uniform',v.mean(1)),('sameClassOtherRank',alt),('first',v[:,0])]:
   row=[k+1,label,name,len(y),actual.mean(),ctrl.mean(),*ci(actual-ctrl,y)];rows.append(row);print(*row[:3],np.round(row[4:9],3))
table(A/'scores.csv',rows)
