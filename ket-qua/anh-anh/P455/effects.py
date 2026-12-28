from audit import *
for f,h in json.loads((A/'locked.json').read_text()).items():assert sha(A/f)==h
rows=[['ext','contrast','delta','lo','hi','wins','classes','gain','loss']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');b=np.load(A.parent/f'P454/{k}.npz');y=z['y'];D,H,R,U,Q,F=z['scores'][:,k].astype(float).T*100
 assert np.array_equal(y,b['y']) and z['gain'][:,0].max()==0
 assert np.max(abs(U-b['scores'][:,k,3].astype(float)*100))<.02
 for label,x in [('original-shuffle',F-H),('mean-shuffle',U-H),('original-repeat',F-R),('original-unique',F-Q)]:
  row=[k+1,label,*ci(x,y)];rows.append(row);print(*row[:2],np.round(row[2:5],4))
table(A/'effects.csv',rows)
