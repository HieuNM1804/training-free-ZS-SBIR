from audit import A,read,ci,table,np
rows=[['split','method','group','n','DD','delta_conditional','delta_total','ci_lo','ci_hi','loss','gain','p200_delta']]
classes=[['split','method','class','n','in','out','class_delta','delta_total','missing_name']]
for k in range(2):
 z=np.load(A/f'{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}');s=z['scores'].astype(float)*100;h=z['hit'];r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][m['indices']]
 assert np.array_equal(z['y'],y) and np.array_equal(h[:,0],(r>0)&(r<=32))
 for j,role in [(5,'inverse'),(1,'pullback')]:
  d=s[:,k,j]-s[:,k,0];p=s[:,2,j]-s[:,2,0];enter=h[:,j]&~h[:,0];leave=h[:,0]&~h[:,j];parts=[('in',enter),('out',leave),('stay_in',h[:,j]&h[:,0]),('stay_out_near',(r>32)&(r<=512)&~enter),('stay_out_deep',(r>512)&~enter),('missing',r<=0)]
  assert (np.stack([u for _,u in parts]).sum(0)==1).all()
  for name,a in parts:
   if not a.any():continue
   v=ci(d*a,y);rows.append([k+1,role,name,a.sum(),s[a,k,0].mean(),d[a].mean(),*v[:3],v[-1],v[-2],(p*a).mean()]);
   if j==5:print(k+1,name,a.sum(),np.round([d[a].mean(),*v[:3],(p*a).mean()],4))
  for c,t in enumerate(m['names']):
   u=y==c;classes.append([k+1,role,t,sum(u),sum(enter&u),sum(leave&u),d[u].mean(),(d*u).mean(),(r[u]<=0).all()])
  if j==5:print('lowest',sorted([v for v in classes[1:]if v[0]==k+1 and v[1]==role],key=lambda q:q[6])[:4])
table(A/'groups.csv',rows);table(A/'classes.csv',classes)
