from audit import *
n=np.zeros((2,83));s=np.zeros((2,83,2,4,2));r=[['group','space','measurement','region','pairs','coverage','effect','lo','hi','positive','classes']];rng=np.random.default_rng(42);ind=rng.integers(0,83,(10000,83))
for k,h in enumerate(['a06ca5adb9ca833abf9b0b17de5eca5f48b82857d876fdef008d0e27362aef9e','9bbc654b56ffc725bd667eca6b3e1f6ec9f90a5e8aaceb27855b520dc92344a9']):
 f=A/f'p746{k}.npz';assert sha(f)==h;z=np.load(f);I=z['ids'];assert np.array_equal(I,np.arange(k,83,2)) and np.array_equal(z['hashes'],np.load(A/f'p745{k}.npz')['hashes']) and z['check']<1e-8 and z['err']<.00005;n[:,I]=z['n'];s[:,I]=z['diff']
assert np.isfinite(s).all()
for j,label in enumerate(['source','other']):
 N=n[j];coverage=N.sum()/(83*32*(15 if j else 1));print(label,N.sum(),coverage,(N>0).sum());assert np.min(N[ind].sum(1))>0
 for h,name in enumerate(['image','text']):
  for l,metric in enumerate(['single','pair']):
   low,high,shuffle,allpos=s[j,:,h,:,l].T
   for key,d in [('low',low),('high',high),('all',allpos),('high-low',high-low),('high-shuffle',high-shuffle)]:
    bs=d[ind].sum(1)/N[ind].sum(1);row=[label,name,metric,key,int(N.sum()),coverage,d.sum()/N.sum(),*np.percentile(bs,[2.5,97.5]),int((d>0).sum()),int((N>0).sum())];r.append(row)
    if key.startswith('high'):print(name,metric,key,np.round(row[6:9],6),row[9])
table(A/'results746.csv',r)
