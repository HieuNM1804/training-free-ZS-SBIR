from audit import *
rows=[['split','method','metric','mean','low','hi','won','C','positive','negative']]
for k in range(2):
 p=A/'alias273a'/str(k); q=A.parent/'P261/word261a'/str(k)
 if not(p/'checksums.json').exists():continue
 m,y,x=read(p);b,yy,u=read(q);assert np.array_equal(y,yy) and m['indices']==b['indices']
 def tokens(path):return np.concatenate([np.load(path/f)['tokens']for f,h in json.loads((path/'checksums.json').read_text())])
 t=tokens(q);z=tokens(p);v=u[:,5:,0];a=v[:,::2];d=v[:,1::2];good=abs(a-d)>20
 for i,arm in enumerate(['route','alias','top32','row','column','with']):
  rank=np.where(z[:,i,:,None]==t[:,None,:],np.arange(10)[None,:,None],10).min(1)
  diff=rank[:,::2]-rank[:,1::2];g=good&(diff!=0);cnt=g.sum(1);ok=cnt>0
  for kind,D in [('accuracy',(((a-d)*diff<0)&g).sum(1)),('advantage',((np.where(diff<0,a,d)-a)*g).sum(1)),('base_accuracy',((a>d)&g).sum(1))]:
   vals=D[ok]/cnt[ok];row=[k+1,arm,kind,*ci(vals,y[ok])];rows.append(row)
   if arm in ['alias','with']:print(*row[:3],np.round(row[3:6],3))
if len(rows)>1:table(A/'adjacent.csv',rows)
