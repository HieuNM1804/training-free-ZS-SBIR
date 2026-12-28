from audit import *
def getset(i,k):
 p=next((A.parent/f'P{i}').glob(f'*/{k}/checksums.json')).parent
 m,y,x=read(p);tok=np.concatenate([np.load(p/f)['tokens']for f,h in json.loads((p/'checksums.json').read_text())]);return m,y,x,tok
rows=[['split','number','variant','prevalence','fraction_in_recover','gain_permitted','conditional_effect','lo','hi','n']]
for k in [0,1]:
 m,y,x,q=getset(279,k); b=x[:,1,0]; col=x[:,5:,0];w=col.argmax(1);j=np.arange(len(q));g=col.max(1)>b+20
 for i in [258,259,260,268,272,275,278,281,282,283]:
  try:m2,y2,u,t=getset(i,k)
  except (KeyError,StopIteration):continue
  if m2['indices']!=m['indices']:continue
  for l in range(1,t.shape[1]):
   cand=t[:,l,:];hit=(q[:,:,None]==cand[:,None,:]).any(-1);em=hit.copy();em[:,:10]=False
   rank=np.where(hit,np.arange(32),32).argmin(1); best=np.where(em,col,b[:,None]).max(1); d=np.where(em,col-b[:,None],0).sum(1)/np.maximum(em.sum(1),1);num=em.any(1)
   rows.append([k+1,i,l,num.mean(),em[j,w][g].mean(),np.maximum(best-b,0).mean(),*ci(d,y)[:3],num.sum()])
   if l==1 or i in [282,283]:print(k+1,i,l,np.round(rows[-1][3:9],3))
table(A/'signals.csv',rows)
