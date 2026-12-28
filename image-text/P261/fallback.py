from audit import *
from access import words
rows=[['split','group','n','valid','route','maxdepth','uncovered_loss','delta','lo','hi','wc','nc','plus','minus']]
for k in (0,1):
 def load_token(j,tag):
  p=A.parent/f'P{j}'/tag/str(k);m,y,x=read(p);a=np.concatenate([np.load(p/f)['tokens'] for f,_ in json.loads((p/'checksums.json').read_text())]);return m,y,x,a
 m,y,x,a=load_token(258,'depth258a');mm,yy,xx,u=load_token(261,'word261a'); assert np.array_equal(y,yy) and m['qsha']==mm['qsha'] and np.array_equal(a[:,0,:],u[:,:10]);w=words();tid=np.array([w.index(n) if n in w else -1 for n in m['names']])[y];miss=(tid>=0)&~(tid[:,None]==u).any(1);early=(tid[:,None,None]==a[:,1:]).any(2);v=x[:,1:,0];base=v[:,0];ub=v.max(1);pas=v[:,1:];j=np.where(early.any(1),early.argmax(1)+1,0);first=v[np.arange(len(j)),j]
 for n,g in [('miss',miss),('emerge',miss&early.any(1)),('nohit',miss&~early.any(1)),('control',~miss)]:
  if g.any():
   row=[k+1,n,g.sum(),(g&(tid>=0)).sum(),base[g].mean(),ub[g].mean(),((100-ub)*g).mean(),*ci((first-base)*g,y)];rows.append(row);print(row[:3],np.round(row[4:10],3))
table(A/'fallback.csv',rows)
