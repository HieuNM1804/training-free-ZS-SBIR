from audit import *
from access import words
w=words();a='round square curved straight long short wide narrow'.split();rows=[]
for k in [0,1]:
 p=A/'cap285b'/str(k)
 if not (p/'checksums.json').exists():continue
 m,y,x=read(p); z=np.concatenate([np.load(p/f)['tokens'] for f,h in json.loads((p/'checksums.json').read_text())]).reshape(len(y),60)
 for i,c in enumerate(m['names']):
  sub=y==i;d=x[sub,2,0]-x[sub,1,0]; ix=np.where(sub)[0];r=ix[np.argsort(d)[len(d)//2]]
  rows.append([1+k,c,m['indices'][r],w[z[r,1]],a[z[r,0]],w[z[r,11]],*x[r,1:3,0]])
 for r in [1,11]:
  v=np.array([w[j] for j in z[:,r]])==np.array(m['names'])[y]; print('literal match',k,r,v.mean())
 print('shape agree at first image before and after',np.mean(z[:,0]==z[:,21]),np.mean(z[:,0]==z[:,22])); print('stability',np.mean(z[:,1]==z[:,11]));print('swap vs neutral',ci(x[:,5,0]-x[:,6,0],y))
if rows:table(A/'examples.csv',[['split','class','query_index','before','attribute','after','AP_before','AP_after']]+rows)
