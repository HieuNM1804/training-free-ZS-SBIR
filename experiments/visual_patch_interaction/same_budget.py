from report import *
meta,z=load();b=Bootstrap(z['class_ids']);s=lambda x:b.ci(b.total(x));out={};t=z['path_data'][:,0];a=z['ap_all'].astype(float)*100
for i,j in [(3,4),(3,5),(3,6),(3,7)]:
 u=t[:,i];v=t[:,j];m=np.minimum(u[:,12:14],v[:,12:14]).min(1);assert m.min()>0
 def split(arr):
  r,n,w=100*arr[:,9:12].T;f,h=arr[:,12:14].T
  return np.array([m*r/f,m*n/h,(f-m)*r/f-(h-m)*n/h,w])
 x,y=split(u),split(v);r,n,ex,sh=x-y;d=r-n
 np.testing.assert_allclose(d+ex+sh,a[:,i]-a[:,j],rtol=0,atol=.0001)
 k=MODES[i]+'-'+MODES[j];out[k]=dict(fixed_count=int(m.sum()),matched=s(d),recovered=s(r),new_loss=s(n),unmatched=s(ex),shared=s(sh),net=s(a[:,i]-a[:,j]),direction=s((d>0).astype(float)),per_100k=s(d*1e5/m))
 print(k,[(v,round(q['mean'],4),[round(e,4) for e in q['ci95']],q['up']) for v,q in out[k].items() if v!='fixed_count'])
write('same_budget_posthoc.json',out)
print('checked',len(z['sketches']),len(np.unique(z['class_ids'])))
