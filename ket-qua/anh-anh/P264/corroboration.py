from audit import *
rows=[['split','group','estimand','n','top1','true','wrongmax','gap','lo','hi','wins','C','up','down']]
for k in [0,1]:
 p=A/'specific264a'/str(k)
 if not (p/'checksums.json').exists():continue
 m,y,x=read(p);r=np.arange(len(y));b=x[:,1,0];K=len(m['names']);z=np.concatenate([np.load(p/f)['alt']for f,_ in json.loads((p/'checksums.json').read_text())]).astype('f8')*100
 false=np.arange(K)!=y[:,None];ap=z[...,0];pr=z[...,1];m1=ap.mean(2);std=ap.std(2);e2=np.sqrt(((ap.sum(2)**2-(ap**2).sum(2))/(32*31)).clip(0))
 for tag,g in [('all',b>=0),('hard',b<20),('rest',b>=20)]:
  for method,v in [('max',ap.max(2)),('second',np.sort(ap,2)[:,:,-2]),('avg',m1),('distinct',e2),('hits',((ap>=50)&(pr>=25)).sum(2)),('count',(ap.argmax(1)[:,:,None]==np.arange(K)).sum(1))]:
   t=v[r,y];neg=np.where(false,v,-1).max(1);ok=(t>neg)+(t==neg)/np.maximum((v==t[:,None]).sum(1),1);row=[k+1,tag,method,g.sum(),100*ok[g].mean(),t[g].mean(),neg[g].mean(),*ci(t[g]-neg[g],y[g])];rows.append(row)
   if tag!='rest':print(row[:3],np.round(row[4:10],3))
if len(rows)>1:table(A/'corroboration.csv',rows)
