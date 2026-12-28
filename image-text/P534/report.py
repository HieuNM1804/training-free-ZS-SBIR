from audit import *
rows=[['ext','group','metric','n','available','mean','lo','hi','wins','classes','gain','loss']];checks=[]
for k in (0,1):
 a=np.load(A/f'terms{k}.npz');b=np.load(A.parent/f'P532/terms{k}.npz');assert all(np.array_equal(a[f],b[f])for f in ('idx','qsha','y','w','words'));v=a['v'].astype(float);u=b['v'].astype(float);y=a['y'];w=a['w'];r=v[:,3];assert np.array_equal(r,u[:,0]) and np.array_equal(v[:,4]<=32,u[:,1]<=32) and np.array_equal(v[:,6],u[:,3]);checks.append([abs(v[:,4]-u[:,1]).max(),abs(v[:,7]-u[:,10]).max()]);base,pos,neg=v[:,:3].transpose(1,0,2);mid=(pos+neg)/2;j=(a['words'][None]==w[:,None]).argmax(1);eligible=np.flatnonzero((w>=0)&(r[np.arange(len(w)),j]>512))
 for group in ('rank','tight'):
  g=[];z=[]
  for i in eligible:
   t=j[i];gap=abs(np.log(r[:,t]/r[i,t]));m=(y!=y[i])&(r[:,t]>512)&(gap<=np.log(1.05)+1e-12)
   if group=='tight':m&=abs(v[:,6,t]-v[i,6,t])<=.25
   p=np.flatnonzero(m)
   if not len(p):continue
   p=p[gap[p]<=np.sort(gap[p])[min(9,len(p)-1)]+1e-12];g.append(i)
   def auc(x):return 100*((x[i,t]>x[p,t])+.5*(x[i,t]==x[p,t])).mean()
   z.append([auc(x) for x in [base,pos,neg,mid,mid-base]]+[auc(mid)-auc(base),100.*(v[i,5,t]<=32),100.*(v[p,5,t]<=32).mean()])
  for name,col in zip(['base','pos','neg','mid','gain','mid-base','reverseHit','reverseControl'],np.array(z).T):
   row=[k+1,group,name,len(g),len(eligible),*ci(col,y[g])];rows.append(row);print(*row[:4],np.round(row[5:8],3))
table(A/'matched.csv',rows);(A/'checks.json').write_text(json.dumps(checks));print(checks)
