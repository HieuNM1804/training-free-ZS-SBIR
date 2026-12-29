from audit import *
rows=[['split','side','delta','lo','hi','wins','classes','gain','loss','min_leave_one','max_leave_one']]
for k in (0,1):
 z=np.load(A/f'ab591{k}.npz');b=np.load(A/f'ab581{k}.npz');y=z['y'];v=z['scores'][:,0].astype(float)*100
 assert np.array_equal(y,b['y']) and np.array_equal(z['idx'],b['idx']) and np.allclose(v[:,0],100*b['scores'][:,0,0],atol=1.e-4)
 assert max(z['checks'])<2.e-5 and z['peakerr']<1.e-6 and len(y)==[1000,840][k]
 for j in [1,3,5,7]:
  d=v[:,j]-v[:,j+1];loo=[d[y!=i].mean() for i in np.unique(y)]
  rows.append([k+1,z['comb'][j],*ci(d,y),min(loo),max(loo)])
  print(k+1,z['comb'][j],np.round(rows[-1][2:7]+rows[-1][-2:],3))
table(A/'stability591.csv',rows)
