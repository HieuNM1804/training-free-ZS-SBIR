from study import *
def link(k):
 names,y,x,h,v,ids,top=read(k);a=100*x[:,:,2];r=x[:,:,4];w={}
 def ci(z,m=None):
  if m is None:m=y>=0
  _,g=np.unique(y[m],return_inverse=True);n=g.max()+1
  if n not in w:w[n]=np.random.default_rng(42).multinomial(n,np.full(n,1/n),10000).astype(float)
  return np.round([z[m].mean(),*np.quantile(w[n]@np.bincount(g,weights=z[m])/(w[n]@np.bincount(g)),[.025,.975])],4).tolist()
 out={'cross':{},'empty':{},'loss':{}}
 for key,j in [('dot',6),('cos',17)]:
  o=out['cross'][key]={};e=out['empty'][key]={};bad=r[:,j]==0
  for i,b in [(1,2),(2,3),(4,4),(7,5)]:
   d=a[:,j+i]-a[:,j];dv=a[:,b]-a[:,1];o[T[i]]=dict(v=ci(dv),text=ci(d),interaction=ci(d-dv),unique=ci(d-dv,~np.isin(np.array(names)[y],list(shared))))
  for nm,m in [('native',r[:,0]>=100),('vroute',r[:,1]>=100),('none',(r[:,0]==0)&(r[:,1]==0)),('persistent',(r[:,j:j+11]==0).all(1)),('wordmiss',v&~h[:,0]),('rescued_visual',r[:,j+4]>=100),('rescued_prompt',r[:,j+8]>=100),('both_visual_strong',(r[:,0]>=100)&(r[:,1]>=100))]:e[nm]=int((bad&m).sum())
  q=out['loss'][key]={};loss=100-a[:,j];goodV=r[:,1]>=100
  for s,mask in [('hit',h[:,0]),('miss',v&~h[:,0]),('other',~v)]:
   for l,t in [('strong',goodV),('weak',~goodV)]:
    g=mask&t;q[s+'_'+l]=dict(n=int(g.sum()),share=float(100*loss[g].sum()/loss.sum()),ap=a[g,j].mean(),blank=int((bad&g).sum()))
 out['norm']=ci(a[:,6]-a[:,17]);out['blank_dot_only']=int(((r[:,6]==0)&(r[:,17]>0)).sum());out['blank_cos_only']=int(((r[:,6]>0)&(r[:,17]==0)).sum());(R/str(k)/'link.json').write_text(json.dumps(out,indent=1,allow_nan=False));return out
