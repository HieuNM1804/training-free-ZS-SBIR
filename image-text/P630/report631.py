from audit import *
x=np.empty((83,16,2,8));rows=[['target','method','pairs','classes','win','delta_raw','lo','hi','delta_sham','slo','shi']]
for k in [0,1]:
 z=np.load(A/f'd631{k}.npz');assert np.array_equal(z['ids'],np.arange(k,83,2));x[z['ids']]=z['v']
assert np.isfinite(x).all();a,b,m,s,h,d,v,g=x.reshape(83,32,8).transpose(2,0,1);i,j=np.triu_indices(32,1);B=np.random.default_rng(42).integers(83,size=(10000,83))
for label,t in [('partner',v),('photo',g)]:
 ok=(i//2!=j//2)&(a[:,i]==a[:,j])&(t[:,i]*t[:,j]<0);n=ok.sum(1);assert n.sum()>0;print('eligible',label,n.sum(),(n>0).sum())
 def wins(u):return (ok*(1+np.sign((u[:,i]-u[:,j])*t[:,i]))*.5).sum(1)
 raw=wins(m);fake=wins(m/h)
 for name,z in [('margin',raw),('paired',wins(m/s)),('shift',fake),('distance',wins(m/d))]:
  def diff(r):
   y=(z-r)*100;return [y.sum()/n.sum(),*np.percentile(y[B].sum(1)/n[B].sum(1),[2.5,97.5])]
  row=[label,name,n.sum(),(n>0).sum(),100*z.sum()/n.sum(),*diff(raw),*diff(fake)];print(*row[:2],np.round(row[4:],4));rows.append(row)
table(A/'results631.csv',rows)
