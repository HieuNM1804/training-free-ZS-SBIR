from pathlib import Path
import csv, numpy as np,json,hashlib
rows=[['split','name','n','default','joint','generic','harp','dolphin','skyscraper','same_top_joint','joint_win','joint_loss']];lex=json.loads(Path('bank.json').read_text())
for k in (0,1):
 z=np.load(f'p807{k}.npz');p=np.load(f'p806{k}.npz');y=z['y'];C=z['classes'].tolist();a=z['ap'].astype(float)*100;t=z['top'];assert np.array_equal(p['pc'][:,:,[0,-2,-1,12,13,32,24]],z['pc'][:,:,:7]);assert z['checks'].max()<.00005
 print('gallery flags',k+1,'eval error',z['checks']);targets=np.isin(y,[C.index(w) for w in lex if w in C]);print('joint gain targets / rest',[(m.sum(),(a[m,1]-a[m,0]).mean())for m in (targets,~targets)])
 for j,w in enumerate(C):
  m=y==j;d=a[m]-a[m,:1];r=[k+1,w,sum(m),a[m,0].mean(),*d[:,[1,2,3,5,6]].mean(0),sum(t[m,1]==t[m,0]),sum(d[:,1]>0),sum(d[:,1]<0)];rows.append(r)
  if w in lex or abs(r[4])>.20 or w=='windmill':print(w,r[2],np.round(r[3:9],3))
  if w in lex:
   term=list(lex).index(w);i=z['words'][term];c={'harp':3,'dolphin':5,'skyscraper':6}.get(w,1);o=t[m,0]==i;u=t[m,c]==i
   print('top1 old new / wins AP / avg gain new correct, retained correct, never correct',sum(o),sum(u),int((d[:,c]>0).sum()),[(int(v.sum()),round(d[v,c].mean(),3))for v in (~o&u,o&u,~o&~u)if v.any()])
  if w=='harp':print('harp photo TP,FP by condition',z['pc'][j,2,:],z['pc'][:,2,:].sum(0)-z['pc'][j,2,:]);print('windmill',z['pc'][C.index('windmill'),2,:]);print('AP negative controls',np.round(a[m].mean(0),3))
with open('spillover.csv','w',newline='')as f:csv.writer(f).writerows(rows)
