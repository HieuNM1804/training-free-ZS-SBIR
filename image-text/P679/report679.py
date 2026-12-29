from audit import *
x=np.zeros((83,28)); rows=[['metric','contrast','mean','lo','hi','classes_positive','classes','gross_up','gross_down']]
for k in range(2):
 z=np.load(A/f'p679{k}.npz'); assert np.array_equal(z['ids'],np.arange(k,83,2)) and z['err']<1.e-10; x[z['ids']]=z['v'];print('identity',z['err'],'traces',z['tr'])
assert np.isfinite(x).all()
for name,cols in [('cos',x[:,:4]),('I',x[:,4:12]),('M',x[:,12:20]),('W',x[:,20:])]:
 a,b,c,d=cols[:,:4].T
 for tag,v in zip(['same','swap_s','other_pair','swap_p','same-swap_s','same-other_pair','same-swap_p','sketch','cross','photo','unshared'],[a,b,c,d,a-b,a-c,a-d,*cols[:,4:].T]):
  row=[name,tag,*ci(v,np.arange(83))];rows.append(row)
  if name in ['cos','I'] or tag in ['same-swap_s','cross']:print(name,tag,np.round(row[2:5],6),row[5])
table(A/'results679.csv',rows)
