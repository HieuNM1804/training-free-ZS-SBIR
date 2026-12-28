from audit import *
from access import words
rows=[['split','group','n','loss','oracle_ceiling','gain_if_observed','pair_gap','lo','hi','npositive','nclasses','up','down']]
for k in [0,1]:
 p=A/'bound268a'/str(k)
 if not (p/'checksums.json').exists():continue
 def fetch(q):
  m,y,x=read(q);z=np.concatenate([np.load(q/f)['tokens'] for f,h in json.loads((q/'checksums.json').read_text())]);return m,y,x,z
 m,y,x,t=fetch(p);b,c,g,u=fetch(A.parent/'P267/aligned267a'/str(k));e,f,a,r=fetch(A.parent/'P261/word261a'/str(k));assert np.array_equal(c,y) and np.array_equal(y,f) and all(m[j]==b[j]==e[j] for j in ('nq','psha','qsha','model','gallery'))
 w=words();true=np.array([w.index(s) if s in w else -1 for s in m['names']])[y];miss=(true>=0)&~(true[:,None]==r).any(1);z=(u==true[:,None,None]).any(-1);loc=z[:,6:55].any(1);null=z[:,55:].any(1);v=x[:,1,0];d=x[:,2,0]-v
 for tag,co in [('all',y>=0),('strict',miss&loc&~null),('covered',miss&loc),('other_miss',miss&~loc),('raw_local',loc&~null)]:
  row=[k+1,tag,int(co.sum()),((100-v)*co).mean(),v.mean()+((100-v)*co).mean(),(d*co).mean(),*ci((x[:,4,0]-x[:,5,0])*co,y)];print(tag,k+1,np.round(row[2:9],4));rows.append(row)
table(A/'ceiling.csv',rows)
