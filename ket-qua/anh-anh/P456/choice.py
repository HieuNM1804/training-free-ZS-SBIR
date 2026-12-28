from audit import *
P=A.parent
rows=[['ext','group','policy','n','ap','vsDD','lo','hi','wins','classes','up','down','vsrank','lo2','hi2']]
def candidates(t):
 ids,j,c=np.unique(t[1:].T.ravel(),return_counts=True,return_index=True);j=j//22
 m=~np.isin(ids,t[0]);assert m.any()
 return ids[m&(c==c[m].max())],ids[m&(j==j[m].min())],ids[m],ids[c==c.max()]
for k in (0,1):
 d=P/f'P350/residual350a/{k}';m,y,X=read(d);s=np.array(m['indices']);n=len(s)
 T=np.concatenate([np.load(d/f)['tokens'] for f,h in json.loads((d/'checksums.json').read_text())]);v,q,b=[np.load(P/f'P{j}/{k}.npz') for j in (302,301,376)]
 assert all(np.array_equal(y,a['y'][s]) for a in (v,q,b)) and np.array_equal(np.sort(T[:,0]),np.sort(q['h'][s]))
 ap=v['ap'].astype(float)*100;H=ap.mean(0);DD=v['x'][:,s,0].astype(float).mean(0)*100;rank=b['ranks'][s];scores=[]
 for i,t in enumerate(T):
  sets=candidates(t);r,j,l,z=[H[ids,y[i]].mean() for ids in sets];both=ap[:,sets[2],y[i]];oracle=np.mean([both[1-a,both[a]==both[a].max()].mean() for a in [0,1]])
  scores.append([DD[i],H[t[0,0],y[i]],r,j,l,z,oracle,max(r,DD[i])])
 B=np.array(scores);assert np.allclose(B[:,1],v['x'][:,s,1].mean(0)*100,atol=.001)
 for tag,h in [('all',np.ones(n,bool)),('miss32',(rank>32).all(1)),('deep',(rank>512).all(1))]:
  print(k+1,tag,h.sum(),np.round(B[h].mean(0),3));
  for label,x in zip(('dd','first','recur','rank','random','incl','crossoracle','oraclekeep'),B.T):
   row=[k+1,tag,label,h.sum(),x[h].mean(),*ci(x[h]-DD[h],y[h]),*ci(x[h]-B[h,3],y[h])[:3]];rows.append(row)
   if label=='recur':print('vs DD',np.round(row[5:8],3),'vs rank',np.round(row[-3:],3))
table(A/'choice.csv',rows)
