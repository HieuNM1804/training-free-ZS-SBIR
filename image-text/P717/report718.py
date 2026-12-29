from audit import *
rows=[['split','domain','arm','metric','classes','n','macro','diff','lo','hi','wins','micro']];detail=[['split','domain','name','n','short1','specific1','short5','specific5','shortAP','specificAP']]
for i in range(2):
 z=np.load(f'p718{i}.npz');o=np.load(f'p717{i}.npz');assert str(z['bank'])==str(o['bank']);ids=z['ids'];mask=np.where(ids>=0)[0];print(i,len(mask),z['cls'][mask]);w=json.loads(Path('names.json').read_text());assert all(w[ids[m]]==z['cls'][m].replace('_',' ') for m in mask)
 for key in ['q','p']:
  a=z[key].astype('f8');n=z[key+'n'];a[:,:,:4]*=100;assert np.isfinite(a).all()
  for j,m in enumerate(mask):
   AP=o['scores'][o['y']==m,0,3:5].mean(0)*100;detail.append([i+1,key,z['cls'][m],n[j],*a[j,:2,0],*a[j,:2,1],*AP]);
  for j,arm in enumerate(['short','specific','generic','shuffle']):
   for k,me in enumerate(['top1','top5','top32','prob','margin','rank']):
    v=a[:,j,k];r=[i+1,key,arm,me,len(mask),n.sum(),v.mean(),*ci(v-a[:,0,k],mask)[:4],v@n/n.sum()];rows.append(r)
    if j==1 and k<5:print(key,me,'short',round(a[:,0,k].mean(),3),'long/diff/CI/wins/micro',np.round(r[6:],3))
 print('AP by exact coverage',[(m,o['scores'][np.isin(o['y'],mask)==m,0,3:5].mean(0)*100) for m in (True,False)])
table(A/'names718.csv',rows);table(A/'byclass718.csv',detail)
