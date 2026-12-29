from audit import *
v=np.empty((83,9,12));gain=np.empty((83,12))
for k in [0,1]:
 z=np.load(A/f'd627{k}.npz');assert np.array_equal(z['ids'],np.arange(k,83,2));v[z['ids']]=z['v'];orig=np.load(A/f'd626v{k}.npz');assert np.array_equal(z['ap'],orig['ap']);gain[z['ids']]=(z['drop'].reshape(-1,32,12)-z['ap'][:,:,None]).mean(1)*100
assert np.max(abs(v[:,3,:].sum(-1)))<1e-5
rows=[['head','contrast','lo','hi','drop_AP','lo','hi','wins']];B=np.random.default_rng(42).integers(83,size=(10000,83))
for h in range(12):
 d=v[:,3,h];m=v[:,8,h];ratio=lambda y: (d[y].sum(-1)/m[y].sum(-1));row=[h,d.sum()/m.sum(),*np.percentile(ratio(B),[2.5,97.5]),*ci(gain[:,h],np.arange(83))[:4]];print(h,np.round(row[1:],6));rows.append(row)
for j in [0,1]:
 fit=np.arange(83)[j::2];test=np.arange(83)[1-j::2];idx=v[fit,3,:].sum(0).argmin();print('source fold',j,'predicted',idx,'effect',ci(gain[test,idx],test)[:4])
table(A/'results627.csv',rows)
