from audit import *
rows=[['ext','n','scale','metric','mean','lo','hi','wins','classes','gain','loss']];ck=[]
for k in (0,1):
 a=np.load(A/f'terms{k}.npz');b=np.load(A.parent/f'P531/terms{k}.npz');c=np.load(A.parent/f'P536/terms{k}.npz');ii=a['I'];g=np.flatnonzero((b['w']>=0)&(b['ranks'][:,0]>512));assert np.array_equal(ii,g);assert all(np.array_equal(a[f],b[f])and np.array_equal(a[f],c[f]) for f in ('idx','psha','qsha','y'))
 s=a['scores'].astype(float)*100;u=a['stats'].astype(float);y=a['y'][ii];h=(u[:,:,0]<=32)*100.;assert np.array_equal(u[:,1,1],u[:,3,1]);print('AP',s[:,k].mean(0),'hit',h.sum(0)/100)
 for j,d,l in [(0,c,0),(1,b,5),(2,c,1),(5,b,5),(6,c,2)]:
  e=abs(s[:,:,j]-100*d['scores'][ii,:,l].astype(float));assert e.max()<.01 and np.array_equal(h[:,j]>0,d['hit'][ii,l]);ck.append([k,j,float(e.max()),float(e.mean())])
 for tag,i,j in [('centered',1,2),('raw',5,6),('dd_to_diagonal',3,2),('dd_to_common',3,1)]:
  assert np.array_equal(u[:,j,1],u[:,i,1])
  for label,x in [('cutoff',u[:,j,2]-u[:,i,2]),('hit',h[:,j]-h[:,i]),('AP',s[:,k,j]-s[:,k,i]),('P200',s[:,2,j]-s[:,2,i])]:
   row=[k+1,len(ii),tag,label,*ci(x,y)];rows.append(row);print(*row[:4],np.round(row[4:7],3))
table(A/'effects.csv',rows);(A/'checks.json').write_text(json.dumps(ck,indent=2))
