from audit import *
for f,h in json.loads((A/'locked.json').read_text()).items():assert sha(A/f)==h
rows=[['ext','contrast','delta','lo','hi','wins','classes','gain','loss']]
for k in [0,1]:
 z=np.load(A/f'{k}.npz');other=np.load(A.parent/f'P453/{k}.npz');y=z['y'];D,G,M,U,C,F=z['scores'][:,k].astype(float).T*100
 assert np.array_equal(y,other['y']) and np.array_equal(C,other['scores'][:,k,4].astype(float)*100)
 assert np.array_equal(z['hit'][:,0],z['hit'][:,5]);e,std,gate=z['gain'].T
 assert e.max()<1e-5;print(k,'err',e.max(),'medians',np.median(std),np.median(gate),'DD diff',abs(D-F).max())
 for label,x in [('gate',.5*(G-C+F-M)),('message',.5*(M-C+F-G)),('gate_minus_message',G-M),('interaction',F-M-G+C),('gate_only',G-C),('message_only',M-C),('gate_after_message',F-M),('message_after_gate',F-G),('spatial',F-U)]:
  row=[k+1,label,*ci(x,y)];rows.append(row);print(*row[:2],np.round(row[2:5],4))
table(A/'effects.csv',rows)
