from audit import *
rows=[['split','group','n','new','DD','first','DDnext','oracle','delta','lo','hi','vs_next','vlo','vhi']]
for k in [0,1]:
 a=np.load(A/f'{k}candres317.npz');j=a['idx'];y=a['y'];x=a['ap'].astype(float)*100;u=a['use'][:,:32];r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][j];m,b,s=read(A.parent/f'P310/null310a/{k}');assert np.array_equal(y,b) and np.array_equal(j,m['indices']);dd=x[:,0];o=x[:,:33].max(1);n=np.maximum(dd,x[:,33:].max(1));f=x[np.arange(len(x)),np.where(u.any(1),u.argmax(1)+1,0)];print('drift',abs(dd-s[:,1,0]).mean(),abs(dd-s[:,1,0]).max());assert abs((dd-s[:,1,0]).mean())<.01
 for tag,g in [('all',r!=0),('out',r>32),('tail',r>512),('in',(r>0)&(r<=32)),('missing',r<0)]:
  row=[k+1,tag,g.sum(),u[g].sum(1).mean(),*[z[g].mean() for z in (dd,f,n,o)],*ci((o-dd)[g],y[g])[:3],*ci((o-n)[g],y[g])[:3]];rows.append(row);print(k+1,tag,np.round(row[2:],3))
table(A/'bound.csv',rows)
