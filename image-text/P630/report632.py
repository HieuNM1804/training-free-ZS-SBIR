from audit import *
x=np.empty((83,16,2,6));rows=[['target','method','pairs','classes','win','delta_raw','lo','hi','sign0','sign1','mse_improvement','lo_mse','hi_mse']]
for k in [0,1]:
 z=np.load(A/f'd632{k}.npz');assert np.array_equal(z['ids'],np.arange(k,83,2));x[z['ids']]=z['v']
assert np.isfinite(x).all();a,b,m,shift,v,g=x.reshape(83,32,6).transpose(2,0,1);i,j=np.triu_indices(32,1);B=np.random.default_rng(42).integers(83,size=(10000,83))
for label,t in [('partner',v),('photo',g)]:
 ok=(i//2!=j//2)&(a[:,i]==a[:,j])&(t[:,i]*t[:,j]<0);n=ok.sum(1);assert n.sum()>0;print('eligible',label,n.sum(),(n>0).sum())
 def wins(u):return (ok*(1+np.sign((u[:,i]-u[:,j])*t[:,i]))*.5).sum(1)
 raw=wins(m);corr=wins(m+shift);z=(corr-raw)*100;d=((m-t)**2-(m+shift-t)**2).mean(1);row=[label,'mean_shift',n.sum(),(n>0).sum(),100*corr.sum()/n.sum(),z.sum()/n.sum(),*np.percentile(z[B].sum(1)/n[B].sum(1),[2.5,97.5]),(m*t>0).mean(),((m+shift)*t>0).mean(),*ci(d,np.arange(83))[:3]];print(label,row[2:]);rows.append(row)
table(A/'results632.csv',rows)
