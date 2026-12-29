from audit import *
parts=[np.load(A/f'ab614{k}.npz') for k in range(2)]
y=np.concatenate([z['ids'] for z in parts]);assert sorted(y)==list(range(83))
v=np.concatenate([z['wins'] for z in parts]);assert v.shape==(83,2,2,8,16) and np.isfinite(v).all() and 0<=v.min()<=v.max()<=15
old=np.concatenate([np.load(A.parent/f'P575/d586{k}.npz')['wins'] for k in range(2)])
print('FP reproduction error',np.abs(v[:,:,:,0]-old[:,:,:,0]).max());assert np.allclose(v[:,:,:,0],old[:,:,:,0],atol=.001)
x=v.astype(float).mean(-1)*100/15;N=['FP','square','A','B','self','reverse','split_pair','split_photo']
rows=[['target','arm','baseline','exact','other','delta','lo','hi','wins','classes','up','down']];by=[['class','target','metric',*N]]
for i,domain in enumerate(['sketch','photo']):
 q,r=x[:,i,0],x[:,i,1]
 for c,a,b in zip(y,q,r):by.extend([[c,domain,'source',*a],[c,domain,'other',*b]])
 print(domain,'source',np.round(q.mean(0),4),'other',np.round(r.mean(0),4))
 for j,controls in [(2,[0,1,4,6]),(3,[0,1,4,5,7])]:
  for b in controls:
   item=[domain,N[j],N[b],q[:,j].mean(),r[:,j].mean(),*ci(r[:,j]-r[:,b],y)];rows.append(item);print(*item[:3],np.round(item[5:9],4))
table(A/'effects.csv',rows);table(A/'classes.csv',by)
