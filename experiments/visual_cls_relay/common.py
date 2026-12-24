from report import *
meta,z=load();bs=Bootstrap(z['class_ids']); counts=z['joint'].sum(1).astype(np.int64);N=counts.sum((1,2));w=counts[:,0].sum(1);eq=counts[:,1].sum(1)
def change(i,j):
 a,b=z['pair_changes'][:,meta['pairs'].index([i,j]),:2].astype(np.int64).T
 return a,b
A,a=change(2,1);B,b=change(6,1);C,c=change(6,2)
h=A+a+B+b-C-c
assert (h%2==0).all() and (h>=0).all()
j=h//2
lo=w-A-B+np.maximum(0,j-np.minimum(a,b)); hi=w+eq-A-B+np.minimum(np.minimum(A,B),j)
# Allow only strict positive/negative order in the second, near-margin sample.
assert np.all((0<=lo)&(lo<=hi)&(hi<=w+eq))
near=z['path_data'][:,1,1].sum((1,2));strict=near[:,0]-near[:,6]-near[:,11]
assert (strict>=0).all()
ci=lambda x,y:bs.ci(bs.total(x)*100,bs.total(y))
out=dict(total=N.sum(),FP_wrong_min=w.sum(),FP_ties=eq.sum(),common_min=lo.sum(),common_max=hi.sum(),share_lo=ci(lo,w+eq),share_hi=ci(hi,w),class_lo=bs.total(lo)/bs.total(w+eq),class_hi=bs.total(hi)/bs.total(w),neighbors=near[:,0].sum(),remaining=strict.sum(),near_pp=ci(strict,near[:,0]))
write('common.json',out);print(out)
