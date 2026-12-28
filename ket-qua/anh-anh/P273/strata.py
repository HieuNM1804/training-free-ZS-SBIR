from audit import *
from access import words
rows=[['split','arm','stratum','n','AP','delta','lo','hi','wins','classes','up','down','name_top1','col_AP','fix','break','enter','exit']];v=np.array(words())
for k in (0,1):
 p=A/'alias273a'/str(k);q=A.parent/f'P261/word261a/{k}'
 if not(p/'checksums.json').exists():continue
 m,y,x=read(p);a,b,u=read(q)
 assert all(m[i]==a[i] for i in ['gallery','indices','model','qsha','psha']) and np.array_equal(y,b)
 def ids(d):return np.concatenate([np.load(d/f)['tokens'] for f,h in json.loads((d/'checksums.json').read_text())])
 t=ids(q);c=ids(p);target=np.array(m['names'])[y];h=(v[t]==target[:,None]);has=np.isin(target,v);r=np.arange(len(y));z=u[:,5:,0];ref=x[:,1,0]
 for j,name in enumerate(['Route','alias','top32','row','column','with'],1):
  w=c[:,j-1,0];ii=t==w[:,None];assert ii.any(1).all();peak=z[r,ii.argmax(1)]
  for label,g in [('all',y>=0),('first',h[:,0]),('next',~h[:,0]&h.any(1)),('miss',has&~h.any(1)),('absent',~has)]:
   ap=x[g,j,0];row=[k+1,name,label,int(g.sum()),ap.mean(),*ci(ap-ref[g],y[g]),(v[w[g]]==target[g]).mean(),peak[g].mean(),*(x[g,j,4:8].mean(0)/100)];rows.append(row)
   if name=='alias' or label=='all':print(row[:4],np.round(row[4:8],3),np.round(row[-6:],2))
if len(rows)>1:table(A/'strata.csv',rows)
