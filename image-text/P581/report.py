from audit import *
names={'ab581':['FP','Hq','Nq','HNq','Hp','Np','HNp','H_both','N_both','HN_both']}
for task,arms in names.items():
 rows=[['ext','variant','ref','mAP','delta','lo','hi','wins','class_total','up','down','P200','first']]
 for k in [0,1]:
  f=A/f'{task}{k}.npz'
  if not f.exists():continue
  with np.load(f)as z:
   v=z['scores']*100.;y=z['y'];ids=z['idx'];assert max(z['checks'])<2e-5 and len(y)==[1000,840][k]
   assert (np.unique(y,return_counts=True)[1]==40).all()
   with np.load(A.parent/f'P575/ab580{k}.npz')as ref:
    assert np.array_equal(ids,ref['idx']) and np.array_equal(y,ref['y'])
    err=abs(v[:,:,[0,3,6,9]]-100*ref['scores'][:,:,[1,2,3,4]])
    print('prior AP drift',err[:,0].mean(0),'peak',int(z['peak']),'time',float(z['elapsed']))
    assert err[:,0].mean()<.1
   def show(j,b):
    r=[k+1,arms[j],arms[b],float(v[:,0,j].mean()),*ci(v[:,0,j].astype('f8')-v[:,0,b],y),*v[:,1:,j].mean(0)]
    rows.append(r);print(*r[:3],np.round(r[3:8],3))
   for j in range(len(arms)):show(j,0)
   for j,b in [(1,2),(1,4),(2,5),(7,8)]:show(j,b)
 if len(rows)>1:table(A/(task+'.csv'),rows)
