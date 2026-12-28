from audit import *
rows=[['split','role','mAP','delta','lo','hi','wins','C','gain','loss','new','gone','deep','DD_same']];pairs=[['split','role','target','n','AUC','lo','hi','wins','C','up','down']]
def auc(m,d):
 mask=(d[:,1:,None]>0)&(d[:,None,1:]<0);num=mask.sum((1,2));use=num>0
 a=m[:,1:,None]-m[:,None,1:];res=(((a>0)+.5*(a==0))*mask).sum((1,2));return use,res[use]/num[use]
for k in [0,1]:
 p=A.parent/f'P350/residual350a/{k}';m,y,x=read(p);sel=m['indices'];ap=x[:,1:,0];d=ap-ap[:,:1];i=np.arange(len(y));tokens=np.concatenate([np.load(p/f)['tokens'] for f,h in json.loads((p/'checksums.json').read_text())]);r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][sel];w=np.load(A.parent/f'P295/eval{k}.npz')['w'][y];h=(tokens==w[:,None,None]).any(2);assert np.array_equal(h[:,0],(r>0)&(r<=32))
 u=np.load(A/f'{k}.npz')['selector'];assert np.isfinite(u).all();cv=np.load(A.parent/f'P370/{k}.npz');assert np.array_equal(y,cv['y']);v=cv['values'][:,0].mean(1);assert v.shape==d.shape
 for j,role in enumerate(['locked','permuted','unlocked','entropy','DD']):
  s=u[:,j] if j<4 else np.zeros_like(d);a=s.argmax(1);enter=h[i,a]&~h[:,0];lost=h[:,0]&~h[i,a];z=[k+1,role,ap[i,a].mean(),*ci(d[i,a],y),enter.sum(),lost.sum(),sum(enter&(r>512)),(a==0).sum()];rows.append(z);print(k+1,role,np.round(z[2:6],4),np.array(z[-4:]))
  for target,dd in [('free',d),('oracle_fixed',v-v[:,:1])]:
   mask,xs=auc(s,dd);val=ci(xs,y[mask]);pairs.append([k+1,role,target,mask.sum(),*val]);
   if j==0:print(target,mask.sum(),np.round(val[:3],5))
table(A/'results.csv',rows);table(A/'auc.csv',pairs)
