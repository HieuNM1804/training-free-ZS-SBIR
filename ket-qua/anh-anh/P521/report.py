from audit import *
rows=[['ext','probe','layer','n','mean','lo','hi','positive','classes','gain','loss']];checks=[]
for k in (0,1):
 a=np.load(A/f'terms{k}.npz');y=a['y'];u=a['win'];I,J=a['i'],a['j'];S=a['sim'].astype('f8');ref=np.load(A.parent/f'P301/{k}.npz');assert np.array_equal(y,ref['y'][a['idx']]);assert np.array_equal(u,ref['h'][a['idx'],0]);assert np.isfinite(S).all() and S.shape==(73,len(I));assert np.array_equal(np.stack([I,J]),np.array(np.where(u[:,None]==u)));print('err',k,a['err']);idx=[];out=[]
 for i in range(len(y)):
  cand=(I==i)&(J!=i);pos=cand&(y[J]==y[i]);neg=cand&(y[J]!=y[i]);
  if not pos.any() or not neg.any():continue
  m=S[:,pos,None]-S[:,None,neg];out.append(((m>0)+.5*(m==0)).mean((1,2))*100);idx.append(i)
 z=np.array(out);idx=np.array(idx);np.savez_compressed(A/f'auc{k}.npz',z=z,idx=idx);checks.append([len(idx),len(np.unique(y[idx])),len(np.unique(u[idx])),int((a['w'][idx]==u[idx]).sum())]);print('population',checks[-1]);assert np.all(z[:,0]==50)
 def stat(role,j,col):
  row=[k+1,role,j,len(idx),*ci(col,y[idx])];rows.append(row)
  if j in [0,6,11] or role=='dd':print(k+1,role,j,np.round(row[4:7],3))
 stat('dd',-1,z[:,-1]);
 for j in range(12):
  for h,role in enumerate(['cls','mean','gram','shuffle','diag','off']):stat(role,j,z[:,h*12+j])
  stat('vsDD',j,z[:,24+j]-z[:,-1]);stat('vsShuffle',j,z[:,24+j]-z[:,36+j]);stat('vsDiag',j,z[:,24+j]-z[:,48+j])
table(A/'probes.csv',rows);(A/'checks.json').write_text(json.dumps(checks,indent=2))
