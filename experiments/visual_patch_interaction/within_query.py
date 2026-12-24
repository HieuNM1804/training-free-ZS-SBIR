from report import *
meta,z=load();b=Bootstrap(z['class_ids']);stats=lambda a:b.ci(b.total(a));res={};cost={}
for j in [2,3,4,5,6,7,8,9]:
 v=z['path_data'][:,0,j];f,h=v[:,12:14].T;r,n,w=100*v[:,9:12].T;k=MODES[j]
 q=np.minimum(f,h);cf=np.divide(r,f,where=f>0,out=np.zeros_like(f));ch=np.divide(n,h,where=h>0,out=np.zeros_like(h))
 gross=(f-q)*cf-(h-q)*ch;cost[k]=q*(cf-ch);ap=100*(z['ap_all'][:,j].astype(float)-z['ap_all'][:,1]);np.testing.assert_allclose(gross+cost[k]+w,ap,atol=.0001,rtol=0)
 assert not ((f==0)&(r!=0)).any() and not ((h==0)&(n!=0)).any()
 res[k]=dict(covered=int((q>0).sum()),matched_cost=stats(cost[k]),unmatched=stats(gross),shared=stats(w),net=stats(ap),mean_price_ratio=b.ci(b.total(q*ch),b.total(q*cf)),freq=b.ci(b.total((q>0)&(cf<ch)),b.total(q>0)))
 c=res[k]['matched_cost'];print(k,res[k]['covered'],np.round([res[k]['unmatched']['mean'],c['mean'],*c['ci95'],res[k]['shared']['mean'],res[k]['net']['mean'],res[k]['mean_price_ratio']['mean'],res[k]['freq']['mean']],4),c['up'],c['down'])
res['contrast']=stats(cost['Padd']-cost['P01']);print(res['contrast']);write('within_query_posthoc.json',res)
