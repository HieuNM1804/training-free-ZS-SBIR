from audit import A,read,ci,table,np
rows=[['split','role','metric','value','delta','lo','hi','wins','C','gain','loss','new','lost','deep']];contrasts=[]
roles=['DD','metric','tangent','radial','permutation','reflection','isotropic']
for k in range(2):
 z=np.load(A/f'{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}');col=list(range(7));s=z['scores'][:,:,col].astype(float)*100;h=z['hit'][:,col];r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][m['indices']]
 assert np.array_equal(y,z['y']) and np.array_equal(h[:,0],(r>0)&(r<=32)) and s.shape==(len(y),3,7)
 assert np.abs(s[:,k,0]-x[:,1,0]).max()<.002 and np.isfinite(s).all()
 print('DD check',k+1,abs(s[:,k,0]-x[:,1,0]).max(),'variation percentiles',np.percentile(z['gain'],[0,5,50,95,100]))
 for j,role in enumerate(roles):
  for u,metric in enumerate(['APall','AP200','P200']):
   a=s[:,u,j];d=a-s[:,u,0];row=[k+1,role,metric,a.mean(),*ci(d,y),sum(h[:,j]&~h[:,0]),sum(h[:,0]&~h[:,j]),sum(h[:,j]&(r>512))];rows.append(row)
   if u==k:print(k+1,role,np.round(row[3:7],4),*[int(v) for v in row[-3:]])
  contrasts.append([k+1,role,*ci(s[:,k,1]-s[:,k,j],y)])
table(A/'scores.csv',rows);table(A/'vs.csv',[['split','control','delta','lo','hi','wins','C','gain','loss']]+contrasts)
