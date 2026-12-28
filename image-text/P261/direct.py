from audit import *
from access import words
from collections import Counter
rows=[['split','class','n','hard','base','top32','useful','n_direct','n_alternate','rank50','winner','rescues','dominated_by_one']];w=np.array(words())
for k in range(2):
 p=A/'word261a'/str(k)
 if not (p/'checksums.json').exists():continue
 m,y,x=read(p);a=np.concatenate([np.load(p/f)['tokens'] for f,_ in json.loads((p/'checksums.json').read_text())]);v=x[:,5:,0];P=x[:,5:,1];base=x[:,1,0];hard=base<20
 for i,c in enumerate(m['names']):
  g=(y==i)&hard;h=v[g];z=w[a[g]];b=(h>=50)&(P[g]>=25);n=b.any(1).sum();direct=((z==c)&b).any(1).sum();bests=z[np.arange(len(z)),h.argmax(1)];ctr=Counter(str(r) for r in bests[b.any(1)]);winner=ctr.most_common(1) or [('-',0)]
  r=[k+1,c,int((y==i).sum()),g.sum(),base[g].mean() if g.any()else None,h.max(1).mean() if g.any()else None,n,direct,n-direct,np.median(b.argmax(1)[b.any(1)]+1)if n else None,*winner[0],sum((b.sum(1)==1))];rows.append(r)
  if n>=3:print(k+1,c,g.sum(),n,direct,ctr.most_common(4))
 print('hard totals',np.array([[r[j] for j in (3,6,7,8,12)] for r in rows[1:] if r[0]==k+1]).sum(0))
 for j in [1,2,5,10,32]:
  win=v[:,:j].max(1);print(k+1,j,'R>=50',int(sum(hard&(win>=50))),'mAP if correct only hard',np.where(hard,np.maximum(win,base),base).mean())
if len(rows)>1:table(A/'direct.csv',rows)
