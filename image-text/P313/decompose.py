from audit import *
rows=[['split','set','n','control','protected','target','changed_pct','replaced_mass','protection','lo','hi','won','C','target_gain','tlo','thi','share_protection']]
for k in (0,1):
 old=np.load(A.parent/f'P311/{k}mass311.npz');new=np.load(A/f'{k}mass313.npz');a=new['x'];b=old['x'];y=new['y'];r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];assert np.array_equal(y,old['y']) and np.array_equal(a[:,:,[0,4,5,6]],b[:,:,[0,4,5,6]])
 d=100*b[:,:,2].astype(float).mean(0);p=100*a[:,:,2].astype(float).mean(0);t=100*a[:,:,0].astype(float).mean(0)
 for tag,g in [('all',r!=0),('covered',r>0),('in',(r>0)&(r<=32)),('out',r>32),('tail',r>512),('missing',r<0)]:
  row=[k+1,tag,int(g.sum()),d[g].mean(),p[g].mean(),t[g].mean(),100*(a[:,g,8]>1.e-7).mean(),100*a[:,g,8].mean(),*ci((p-d)[g],y[g])[:5],*ci((t-p)[g],y[g])[:3],100*(p-d)[g].mean()/(t-d)[g].mean()];rows.append(row);print(k+1,tag,np.round(row[2:],3))
table(A/'decomposition.csv',rows)
