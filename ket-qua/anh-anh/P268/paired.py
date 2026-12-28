from audit import *
from access import words
rows=[['split','group','mode','n','baseline','mAP','delta','lo','hi','won','classes','plus','minus','fix','break','new','gone','net200','top10_added','top10_lost']]
for k in (0,1):
 def gett(s):
  f=A.parent/s/str(k);m,y,x=read(f); z=np.concatenate([np.load(f/a)['tokens'] for a,h in json.loads((f/'checksums.json').read_text())]);return m,y,x,z
 if not (A/'bound268a'/str(k)/'checksums.json').exists():continue
 m,y,x,t=gett('P268/bound268a');n,b,v,u=gett('P267/aligned267a');o,c,w,r=gett('P261/word261a');assert np.array_equal(y,c) and np.array_equal(y,b) and all(m[l]==n[l]==o[l] for l in ('model','gallery','qsha','psha','nq','n'))
 names=words();truth=np.array([names.index(i) if i in names else -1 for i in m['names']])[y];assert t.shape[1]+1==x.shape[1] and np.array_equal(t[:,0,:5],u[:,0,:5]);hit=(truth[:,None,None]==t).any(-1);miss=(truth>=0)&~(truth[:,None]==r).any(1);loc=(truth[:,None,None]==u[:,6:55]).any((1,2));shift=(truth[:,None,None]==u[:,55:]).any((1,2));
 for tag,g in [('all',y>=0),('miss',miss),('local',miss&loc),('specific',miss&loc&~shift),('rest',~miss),('blind',miss&~loc)]:
  if not g.any():continue
  for mode,X,i in [('avg',v,2),('ratio',x,2),('reverse',x,3),('joint',x,4),('null',x,5),('sham',x,6)]:
   a=X[g,1,0];b=X[g,i,0];fix,br,join,lost=X[g,i,4:8].mean(0)/100;row=[k+1,tag,mode,g.sum(),a.mean(),b.mean(),*ci(b-a,y[g]),fix,br,join,lost,join-lost,*([int(sum(g&hit[:,i-1]&~hit[:,0])),int(sum(g&~hit[:,i-1]&hit[:,0]))] if mode!='avg' else [None,None])];rows.append(row)
   if mode in ('ratio','avg'):print(k+1,tag,mode,np.round(row[3:9]+row[15:18],2))
if len(rows)>1:table(A/'paired.csv',rows)
