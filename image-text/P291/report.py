from audit import *
from access import get,remote
rows=[['split','group','count','AP','gain_all','src5','src512plus','sib5any','sib32any','sib512all','sib512','other512','excess','lo','hi','win','class','pos','neg','pct','after','ties']]
for k in [0,1]:
 d=A.parent/'P288/rank288a'/str(k);m,y,x=read(d);z=np.load(d/'single.npz');gain=np.column_stack([x[:,list(m['scores']).index('sketch')],z['x'][:,::2]*100]).mean(1)-x[:,0]
 f=A/f'source{k}.npz';path=f'/kaggle/working/rank288a/{k}/'
 if not f.exists():
  print(remote(f"print(Path('{path}source291.log').read_text()[-450:])"));get(path+'source291.npz',f)
 u=np.load(f);assert np.array_equal(y,u['y']);q=u['q'];src=u['src'];p=u['p'][src];h=u['x'];print(len(y),(src>=0).sum())
 ix=np.where(src<0,np.arange(len(q))+m['n'],src)
 def b(a):return np.bincount(ix,weights=a)[ix]
 def c(a):return np.bincount(y,weights=a)[y]
 size=b(None)-1;tail=q>512;other=(c(tail)-b(tail))/(c(None)-b(None));sib=(b(tail)-tail)/np.maximum(size,1)
 for nm,g in [('all',q>0),('tail',tail),('src5',tail&(p<=5)),('src512plus',tail&(p>512)),('typical',(q>0)&(q<=5))]:
  a=g&(src>=0)&(size>0);v=lambda w:w[a].mean()*100
  row=[k+1,nm,sum(a),x[a,0].mean(),gain[a].sum()/len(q),v(p<=5),v(p>512),v(b(q<=5)>(q<=5)),v(b(q<=32)>(q<=32)),v(sib==1),v(sib),v(other),*ci((sib-other)[a]*100,y[a]),v(h[:,0,0]),v(h[:,1:,0].mean(1)),v(h[:,0,2]>1)];rows.append(row);print(nm,np.round(row[2:15]+row[-3:],2))
table(A/'sources.csv',rows)
