import sys
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'P560'))
from audit import np,ci,sha,table,json
rows=[['ext','subset','contrast','n','mean','low','high','positive_classes','classes','gain','loss']]
for k in range(2):
 a,b,c=[np.load(D.parent/f'P{num}/terms{k}.npz') for num in [558,559,560]]
 y=a['y'];assert np.array_equal(y,b['y']) and np.array_equal(y,c['y']) and np.array_equal(a['idx'],c['idx'])
 delta=100*(b['values'][:,0,1].astype(float)-b['values'][:,1,1]);assert len(delta)==[1000,840][k]
 for j,tag in enumerate(['top200_1pct','top200_0.1pct','top200_5pct','all_1pct']):
  sel=c['v'][:,j,0]>0;x=delta[sel];v=c['v'][sel,j,1]*100
  for name,d in [('max_all',delta),('max_matched',x),('bracket',v),('bracket_minus_max',v-x)]:
   t=ci(d,y if name=='max_all' else y[sel]);rows.append([k+1,tag,name,len(d),*t]);
   if j in [0,3]:print(k+1,tag,name,len(d),np.round(t[:3],3))
  assert abs((v.mean()-delta.mean())-((v-x).mean()+(x.mean()-delta.mean())))<1e-6
table(D/'paired.csv',rows)
