from audit import *
rows=[['ext','group','measure','n','mean','lo','hi','wins','classes','gain','loss']];checks=[]
for k in (0,1):
 a=np.load(A/f'terms{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}');r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][m['indices']];h=a['hit'];R=a['ranks'];b=a['obs'];M=a['rates'];v=a['scores'][:,k].astype(float)*100;C=a['ctrl'];assert np.array_equal(y,a['y'])and all(np.array_equal(a[t],m[t])for t in ('psha','qsha')) and np.array_equal(v[:,0],x[:,1,0]);err=a['err'].max(0);print('errors',err);assert err.max()<.001 and (np.diff(b,axis=1)>-.001).all();checks.append(err.tolist());assert all(np.array_equal(r[r>0]>q,R[r>0,0]>q)for q in [32,512])
 for name,g in [('near',(r>32)&(r<=512)),('deep',r>512)]:
  print(k,name,g.sum(),'AP',np.round(v[g].mean(0),2),'hit',h[g].sum(0),'flip',(M[g]>0).sum(0),'bound',(b[g]>0).sum(0),'ctrl',(C[g,4]<=32).sum());
  for tag,z in [('pair',100.*h[:,1]),('neighbor',100.*(C[:,4]<=32)),('specific',100.*h[:,1]-100.*(C[:,4]<=32)),('pair-name',100.*h[:,1]-100.*h[:,3]),('replay-frozen',100.*h[:,1]-100.*h[:,5]),('gap',v[:,1]-v[:,0]),('gap-name',v[:,3]-v[:,0]),('linear',100.*(b[:,1]>0)),('flip',100.*(M[:,1]>0))]:
   row=[k+1,name,tag,int(g.sum()),*ci(z[g],y[g])];rows.append(row)
   if name=='deep':print(tag,np.round(row[4:7],3))
table(A/'effects.csv',rows);(A/'checks.json').write_text(json.dumps(checks))
