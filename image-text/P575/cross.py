from audit import *
parts=[np.load(A/f'd585{k}.npz')for k in range(2)]
y=np.concatenate([p['ids']for p in parts]);assert np.array_equal(np.sort(y),np.arange(83))
x=np.concatenate([p['wins']for p in parts]);assert x.shape==(83,2,2,7,16) and (x>=0).all() and (x<=15).all()
r=x.mean(-1)*100/15
names=['FP','mean','B','A','A_shuffle','centered','centered_shuffle'];rows=[['candidate','negatives','method','win','delta_FP','lo','hi','classes','n','up','down']];by=[['candidate','negatives','class',*names]]
for a,c in enumerate(['sketch','photo']):
 for b,d in enumerate(['same','other']):
  w=r[:,a,b];print(c,d,np.round(w.mean(0),2))
  for j,name in enumerate(names):rows.append([c,d,name,w[:,j].mean(),*ci(w[:,j]-w[:,0],y)])
  for i,z in zip(y,w):by.append([c,d,i,*z])
prev=list(csv.DictReader((A/'d584-classes.csv').open()));assert np.allclose(r[y.argsort(),0,0],[[float(z[n]) for n in names]for z in prev],atol=.001)
table(A/'d585.csv',rows);table(A/'d585-classes.csv',by)
for j in (2,3,5):
 for a in (0,1):
  for b in (0,1):print(names[j],a,b,np.round(ci(r[:,a,b,j]-r[:,a,b,0],y)[:3],2))
