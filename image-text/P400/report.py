from audit import *
roles=['DD','native','natural49','fixed50','relay','natural49-relay','natural49-DD','native-fixed50','interaction']
rows=[['split','set','n','metric','role','value','lo','hi','wins','C','up','down']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');b=np.load(A.parent/f'P399/{k}.npz');dd=np.load(A.parent/f'P376/{k}.npz');r=z['r'].astype(int);y=z['y'];n=len(y);i=np.arange(n);assert np.array_equal(y,dd['y']) and z['gridsha']==dd['gridsha']==b['gridsha'] and np.array_equal(y,b['y']);assert np.array_equal(r[i,:,y],dd['ranks']) and np.array_equal(r[:,0],b['r'][:,0]);r=np.concatenate([r,b['r'][:,2:3]],axis=1)
 m,_,_=read(A.parent/f'P350/residual350a/{k}');pilot=np.isin(i,m['indices']);d=r[:,0];s=d[i,y];pos=s>512
 for name,use in [('nonpilot',~pilot),('all',i>=0)]:
  ix=i[pos&use];lab=[];stats=[]
  for j in ix:
   c=y[j];q=i[(y!=c)&use&(d[:,c]>512)];dist=np.maximum(s[j]/d[q,c],d[q,c]/s[j]);u=q[dist<=min(1.05,np.partition(dist,9)[9])]
   if len(u)==0:continue
   v=r[u,:,c];t=r[j,:,c];lab.append(c);stats.append([((v>t)+.5*(v==t)).mean(0)*100,((t<=32)-(v<=32).mean(0))*100,(np.log2(v/t)).mean(0)])
  print(k+1,name,len(lab));lab=np.array(lab)
  for j,metric in enumerate(['win_pct','excess_pp','log2_ratio']):
   x=np.array(stats)[:,j];p,q,u,v,l=x.T;contrasts=[*x.T,u-l,u-p,q-v,u-p-q+v]
   for tag,t in zip(roles,contrasts):
    c=ci(t,lab);rows.append([k+1,name,len(t),metric,tag,*c]);
    if j==0 or (j==1 and tag in ('natural49','native')):print(metric,tag,np.round(c[:3],3))
table(A/'specificity.csv',rows)
