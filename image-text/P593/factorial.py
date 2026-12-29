from audit import *
rows=[['split','cut','contrast','base','estimate','delta','lo','hi','positive_classes','nclass','gain','loss']];cc=[['split','cut','class','DD','qFP','pFP','bothFP']]
for k in range(2):
 z=np.load(A/f'ab595{k}.npz');y=z['y'];assert max(z['checks'])<2e-5 and np.unique(y,return_counts=True)[1].min()==40
 for n,j in [(593,0),(594,3)]:
  a=np.load(A/f'ab{n}{k}.npz');assert all(np.array_equal(a[i],z[i]) for i in ['psha','qsha','idx','y'])
  e=abs(a['scores'][:,0,0]-z['scores'][:,0,j])*100;print('drift',n,e.mean(),e.max());assert e.mean()<.01
 for name,cut in zip(['scores','other'],[['all','200'],['200','all']][k]):
  v=z[name][:,0,:].astype(float)*100;dd,q,p,b=v.T;assert np.isfinite(v).all()
  for i in np.unique(y):cc.append([k+1,cut,i,*v[y==i].mean(0)])
  print(k+1,cut,np.round(v.mean(0),3))
  for desc,x,t in [('sketch',q,dd),('photo',p,dd),('both',b,dd),('q_given_p',b,p),('p_given_q',b,q),('interaction',b-q,p-dd)]:
   row=[k+1,cut,desc,t.mean(),x.mean(),*ci(x-t,y)];rows.append(row);print(desc,np.round(row[5:9],3))
table(A/'ab595.csv',rows);table(A/'ab595-classes.csv',cc)
