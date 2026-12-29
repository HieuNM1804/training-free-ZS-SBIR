from audit import *
rows=[['ext','control','feature','rows','queries','classes','coverage','win_pct','lo','hi','positive_classes']];g=[]
for k in range(2):
 z=np.load(A/f'p712{k}.npz');p=np.load(A/f'p711{k}.npz');v=z['v'];s=z['source'];assert np.array_equal(p['v'][:,:4],s) and np.array_equal(z['idx'],p['idx']) and np.array_equal(p['y'],z['y']);y=z['y'][s[:,0].astype(int)];deep=s[:,3]>512;assert (v[:,:,0]>=0).all() and (abs(v[:,:,1:])<=v[:,:,0,None]).all() and np.isfinite(v).all();print('deep',k+1,deep.sum())
 for h,group in enumerate(['all','deep','matched']):
  m=deep&(v[:,h,0]>0);cov=m.sum()/deep.sum();n=len(np.unique(y[m]));assert n>0
  for i,name in enumerate(['rank','DD_cos','P376','native','FP'],1):
   x=50*v[m,h,i]/v[m,h,0];u=ci(x,y[m]);r=[k+1,group,name,int(m.sum()),len(np.unique(s[m,0])),n,cov,*[50+t for t in u[:3]],u[3]];rows.append(r);print(*r[:4],np.round(r[6:10],3))
   if h==2 and i in (2,4):g.append(cov>=.8 and u[1]>0)
table(A/'results712.csv',rows);print('gate',g)
