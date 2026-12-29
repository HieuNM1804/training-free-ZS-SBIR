from audit import *
ids=[];vals=[];angles=[];refs=[]
for k in [0,1]:
 z=np.load(A/f'ab617{k}.npz');a=np.load(A/f'ab616{k}.npz');b=np.load(A.parent/f'P575/d599{k}.npz')
 assert z['err']<1.e-8 and all(np.array_equal(z['ids'],q['ids']) for q in [a,b]);ids.extend(z['ids']);vals.append(z['v']);angles.append(a['stats'][...,0]);refs.append(b['ap'][...,0])
assert sorted(ids)==list(range(83))
v=np.concatenate(vals).astype(float)*100;ang=np.concatenate(angles);err=abs(v[:,:,:,0,0]-np.concatenate(refs)*100);print('drift mean/max',err.mean(),err.max());assert err.mean()<.01 and np.isfinite(v).all()
y=np.broadcast_to(np.array(ids)[:,None,None],ang.shape);hi=ang>ang[:,:,::-1];assert hi.sum()==1328
names=['FP','delete','double','drop_max_norm','random_pos','random_neg','opposite'];rows=[['gallery','subset','arm','control','AP','delta','lo','hi','win','classes','up','down']]
for h,g in enumerate(['all','other']):
 for part,use in [('full',np.ones_like(hi)),('high',hi),('low',~hi)]:
  x=v[...,h,:][use];print(g,part,'means',np.round(x.mean(0),3))
  for j,arm in enumerate(names):
   for i in [0]+([3,4,5,6] if j==1 else []):
    r=[g,part,arm,names[i],x[:,j].mean(),*ci(x[:,j]-x[:,i],y[use])];rows.append(r)
    if j==1 and i in [0,4,6]:print(names[i],np.round(r[5:8],3))
table(A/'results617.csv',rows)
