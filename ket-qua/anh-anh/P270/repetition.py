from audit import *
rows=[['split','diagnostic','AP','delta','lo','hi','wins','classes','up','down','top1','support']]
for k in range(2):
 p=A.parent/f'P261/word261a/{k}';m,y,x=read(p);base=x[:,1,0];z=x[:,5:,0];t=np.concatenate([np.load(p/f)['tokens'] for f,h in json.loads((p/'checksums.json').read_text())]);n=len(y);j=np.arange(n);g=np.bincount(t.flatten())[t];a=(np.bincount(t.flatten(),weights=z.flatten())[t]-z)/np.maximum(g-1,1);b=np.array([np.unique(t[y==i])for i in np.unique(y)],dtype=object);H=np.zeros((len(b),32875));
 for i,v in enumerate(b):H[i,v.astype(int)]=1
 for name,sign in [('first',-np.arange(32)+np.zeros_like(z)),('support',g),('class_count',-H.sum(0)[t]),('held_query_ap',a),('best',z)]:
  ix=sign.argmax(1);ap=z[j,ix];row=[k+1,name,ap.mean(),*ci(ap-base,y),(ix==0).mean(),(g[j,ix]>1).mean()];rows.append(row);print(*row[:2],np.round(row[2:6],2),np.round(row[-2:],2))
 for r in (1,2,4,8,16,32):
  mask=np.arange(32)[None,:]<r;u=np.where(mask,z,-1);ix=u.argmax(1);ap=z[j,ix];rows.append([k+1,'oracle'+str(r),ap.mean(),*ci(ap-base,y),(ix==0).mean(),(g[j,ix]>1).mean()])
table(A/'repetition.csv',rows)
