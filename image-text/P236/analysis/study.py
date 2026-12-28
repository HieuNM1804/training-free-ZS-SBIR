from data236 import *
shared={'scissors','tree','wheelchair','windmill'}
def study(k):
 names,y,X,h,v,ids,top=read(k);n=len(y);ap=X[:,:,0]*100;common=X[:,:,2]*100;count=X[:,:,4];data={};change={};cls={};cuts={}
 weights={}
 def ci(arr,mask=None):
  if mask is None:mask=np.ones(n,bool)
  _,z=np.unique(y[mask],return_inverse=True);m=int(z.max()+1)
  if m not in weights:weights[m]=np.random.default_rng(42).multinomial(m,np.full(m,1/m),10000).astype(float)
  w=weights[m];a=arr[mask]
  return np.round([a.mean(),*np.quantile((w@np.bincount(z,weights=a))/(w@np.bincount(z)),[.025,.975]),(np.bincount(z,weights=a)>0).sum()],4).tolist()
 uq=~np.isin(np.array(names)[y],list(shared));b=~h[:,0]&v
 for i,label in enumerate(M):
  base=0 if not i else 1 if i<6 else 6 if i<17 else 17;d=ap[:,i]-ap[:,base];e=count[:,base]==0;f=count[:,i]==0
  q=dict(ap=ap[:,i].mean(),ap200=common[:,i].mean(),hits=count[:,i].mean(),empty=int(f.sum()),fixed=int((e&~f).sum()),broken=int((f&~e).sum()),recover100=int((e&(count[:,i]>=100)).sum()),delta=ci(d),d200=ci(common[:,i]-common[:,base]),unique=ci(common[:,i]-common[:,base],uq))
  if i>=6:
   t=h[:,i-base];q.update(name=100*t[v].mean(),dname=ci((t*1.-h[:,0])*100,v),regain=int((b&t).sum()),lose=int((h[:,0]&v&~t).sum()),gain_on_regain=ci(d*b*t),fix_name_empty=int((e&b&t).sum()),n_empty_miss=int((e&b).sum()))
  data[label]=q;cls[label]=[round(d[y==j].mean(),4)for j in range(len(names))]
 for l,j in [('dot',6),('cos',17)]:
  a=ap[:,j:j+11];p=count[:,j:j+11];empty=p==0;bad=empty[:,0]
  profile=lambda x:int((x&bad).sum())
  dif=lambda a:{s:ci(a[:,i]-a[:,0])for i,s in enumerate(T)}
  effect=lambda arr,bit:ci(np.mean([arr[:,i+bit]-arr[:,i]for i in range(8)if (i&bit)==0],axis=0))
  change[l]=dict(effect={name:effect(a,b0)for name,b0 in zip(['CLS','bias','MLP'],[4,2,1])},
     wording=ci(a[:,8]-a[:,10]),word_patch=ci(a[:,9]-a[:,7]),prompt_interaction=ci(a[:,9]-a[:,7]-a[:,8]+a[:,0]),
     cls_mlp=ci(a[:,5]-a[:,4]-a[:,1]+a[:,0]),c_total=int(bad.sum()),visual20=profile(count[:,1]<20),any_image_fix=profile((p[:,:8]>0).any(1)),all_fail=profile(empty.all(1)),
     prompt100=profile(p[:,8]>=100),cls100=profile(p[:,4]>=100),patch100=profile(p[:,7]>=100),visual100=profile(count[:,1]>=100),
     img100=profile(p[:,:8].max(1)>=100),n_miss=profile(b),all_name_miss=profile(b&~h.any(1)),cls_only=profile(~empty[:,4]&empty[:,8]),prompt_only=profile(empty[:,4]&~empty[:,8]),
     top_same=round((top[:,j]==top[:,j+8]).mean(),5))
 for label,mask in [('all',np.ones(n,bool)),('hit',v&h[:,0]),('miss',b),('other',~v)]:
  diff=ap[:,6]-ap[:,17];cuts[label]=dict(n=int(mask.sum()),mean=diff[mask].mean(),share=ci(diff*mask))
 vocab=set(words())
 out=dict(names=names,counts=np.bincount(y).tolist(),n=n,nname=int(v.sum()),unknown=[s for s in names if s not in vocab],modes=data,cls=cls,change=change,cuts=cuts)
 (R/str(k)/'summary.json').write_text(json.dumps(out,indent=1,allow_nan=False));return out
if __name__=='__main__':
 for k in [0,1]:
  if (R/str(k)/'done.json').exists():print(study(k)['change'])
