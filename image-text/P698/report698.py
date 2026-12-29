from audit import *
rows=[['ext','subset','n','classes','arm','AP','vsDD','lo','hi','contribution','overall_lo','overall_hi','P200']];gate=[]
for k in (0,1):
 z=np.load(A/f'p698{k}.npz');p=np.load(A.parent/'P630'/f'd630{k}.npz');v=z['v'];y=z['y'];assert v.shape==(len(y),45) and p['scores'].shape==(len(y),3,4) and np.array_equal(v[:,38:42],p['scores'][:,1,:]);e=abs(v[:,:4]-p['scores'][:,0,:]);print('replay',e.max(0),'checks',z['checks']);assert e.max()<2e-5 and max(z['checks'])<2e-5 and np.array_equal(y,p['y']) and np.array_equal(z['idx'],p['idx']) and np.isfinite(v).all()
 a=v[:,:6].astype('f8')*100;poor=v[:,6:38].max(1)<=.2; print(k+1,'no word AP>20',poor.sum(),'top32 mass',v[poor,-1].mean());passed=False
 for name,w in [('all',poor==poor),('poor',poor),('useful',~poor)]:
  assert w.any();nc=len(np.unique(y[w]));gain=(100-a[:,0])*w;room=gain.mean()
  for j,label in enumerate(['DD','P376','native','FP','head','tail','ceiling']):
   val=a[:,j] if j<6 else np.full(len(w),100.);d=val-a[:,0];r=[k+1,name,int(w.sum()),nc,label,val[w].mean(),*ci(d[w],y[w])[:3],*ci(d*w,y)[:3],v[w,38+j].mean()*100 if j<6 else ''];rows.append(r)
   if name=='poor':
    print(label,np.round(r[5:12],4))
    if j in (2,3,5) and r[7]>0:passed=True
  if name=='poor':gate.append(passed and room>=80-a[:,0].mean())
print('gate',gate);table(A/'results698.csv',rows)
