from audit import *
rows=[['split','group','N','DD','natural49','pos','neg','conditional','lo','hi','contribution','lo','hi']]
for k in (0,1):
 z=np.load(A.parent/f'P376/{k}.npz');y=z['y'];a,b=z['ranks'][:,[0,2]].astype(int).T;x,t=z['scores'][:,k,[0,2]].astype(float).T*100;d=t-x
 assert len(d)==[14179,12694][k] and np.array_equal(a==0,b==0)
 v=a>0;deep=(a>512)&(b>512);groups={'absent':~v,'hit':v&(a<=32)&(b<=32),'entered':(a>32)&(b<=32),'left':(a<=32)&(b>32),'mid':(a>32)&(b>32)&~deep,'deep':deep};assert np.all(sum(groups.values())==1)
 for name,u in {**groups,'deep_up':deep&(b<a),'deep_dn':deep&(b>a),'deep_eq':deep&(b==a),'all':a>=0}.items():
  if not u.any(): continue
  line=[k+1,name,int(u.sum()),x[u].mean(),t[u].mean(),sum(d[u]>0),sum(d[u]<0),*ci(d[u],y[u])[:3],*ci(u*d,y)[:3]];rows.append(line);print(k+1,name,*np.round(line[2:],4))
table(A/'ap.csv',rows)
