from audit import *
rows=[['split','direction','contrast','effect','lo','hi','wins','classes','gain','loss']]
summary=[['split','representation','metric','base','toward_q','toward_p','away_q','away_p']]
for k in range(2):
 a,b=[np.load(A/f'ab{n}{k}.npz')for n in [593,594]]
 assert all(np.array_equal(a[j],b[j])for j in ['y','idx','qsha','psha','qangle','pangle'])
 assert max(b['checks'])<2e-5
 y=a['y'];x=a['scores'][:,0].astype('f8')*100;v=b['scores'][:,0].astype('f8')*100
 assert np.isfinite(v).all() and v.shape==x.shape==(len(y),10)
 cells=[x[:,5:],v[:,:5],v[:,5:],x[:,:5]]
 names=['FP cosine','FP text','Route cosine','Route text']
 for name,z in zip(names,cells):
  summary.append([k+1,*name.split(),*z.mean(0)]);print(k+1,name,np.round(z.mean(0),3))
 for j,direction in [(1,'toward'),(3,'away')]:
  effects=[z[:,j]-z[:,j+1]for z in cells];f,u,r,t=effects
  for label,d in zip(names+['text given FP','text given Route','Route given cosine','Route given text','interaction','diagonal'],effects+[u-f,t-r,r-f,t-u,t-r-u+f,t-f]):
   item=[k+1,direction,label,*ci(d,y)];rows.append(item)
   if j==1:print(label,np.round(item[3:6],3))
table(A/'contrast594.csv',rows);table(A/'score594.csv',summary)
