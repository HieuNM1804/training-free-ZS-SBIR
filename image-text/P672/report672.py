from audit import *
rows=[['split','match','contrast','mean_log','lo','hi','wins','eligible','fwd_mass','rev_mass','base_residual','pass']]
for k in (0,1):
 p=A/f'p672{k}.npz';z=np.load(p);o=np.load(A.parent/'P670'/f'p671{k}.npz');assert all(np.array_equal(z[f],o[f]) for f in ['ap','idx','y','names','folds']);print(k,sha(p),z['v'].shape);n=len(z['names']);X=z['v'].reshape(2,2,2,n,n,6);assert np.isfinite(X).all()
 for i,tag in enumerate(['selection','heldout']):
  a=X[:,:,i];h=a[...,1];assert np.allclose(a[...,0],o['v'][...,0].reshape(2,2,n,n)) and np.all(h<=a[...,0]+1e-10)
  w=h.min(0);den=w.sum(2);ok=(den>0).all(0);assert ok.any()
  cov=w[:,ok].sum()/a[...,0].sum((1,2,3));print(tag,ok.sum(),n,cov,'unbalanced mass',h.sum((1,2,3))/a[...,0].sum((1,2,3)))
  def estimate(j):
   u=np.divide(a[...,j],h,out=np.zeros_like(h),where=h>0);return (((u*w).sum(3)[:,:,ok])/den[:,ok]).mean(1)
  assert abs(estimate(3+i)).max()<1e-9
  b=estimate(4);f,r=estimate(5)
  for name,y,base in [('forward',f,b[0]),('reverse',r,b[1]),('gap',f-r,b[0]-b[1])]:
   v=ci(y,np.arange(len(y)))[:5];passed=v[1]>0 and ok.mean()>=.50 and cov[0]>=.10
   rows.append([k+1,tag,name,*v,*cov,base.mean(),bool(passed) if name!='reverse' else 'NA']);print(name,np.round(v,5),base.mean(),passed)
table(A/'results672.csv',rows)
