from audit import *
from access import words
rows=[['split','sample','n','ap','delta','lo','hi','wins','classes','up','down','aligned_any','shifted_any','both','only_aligned','only_shift','gained_name','lost_name','control_max_abs']]
for k in [0,1]:
 p=A/'aligned267a'/str(k)
 if not (p/'checksums.json').exists():continue
 m,y,x=read(p);b=A.parent/'P261/word261a'/str(k);mm,yy,t=read(b);assert np.array_equal(y,yy) and m['qsha']==mm['qsha']
 def tok(f):return np.concatenate([np.load(f/n)['tokens']for n,s in json.loads((f/'checksums.json').read_text())])
 w=words();tid=np.array([w.index(c) if c in w else -1 for c in m['names']])[y];f=tok(p);j=tok(b);assert (f[:,0]==j[:,:5]).mean()>.999
 hit=(f==tid[:,None,None]).any(-1);a=hit[:,6:55].any(1);s=hit[:,55:].any(1);v=x[:,:,0];miss=(tid>=0)&~(j==tid[:,None]).any(1)
 for label,g in [('all',y>=0),('miss',miss),('rest',~miss),('hard',v[:,1]<20)]:
  row=[k+1,label,g.sum(),v[g,1].mean(),*ci((v[:,2]-v[:,1])[g],y[g]),*(int((g&q).sum()) for q in [a,s,a&s,a&~s,s&~a,hit[:,1]&~hit[:,0],hit[:,0]&~hit[:,1]]),abs(v[g,6]-v[g,1]).max()];rows.append(row);print(k+1,label,np.round(row[2:7]+row[11:],3))
if len(rows)>1:table(A/'localization.csv',rows)
