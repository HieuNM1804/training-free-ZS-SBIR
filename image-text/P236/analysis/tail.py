from report import *
for k in (0,1):
 p=R/str(k);n,y,x,h,v,ids,top=read(k);w=np.random.default_rng(42).multinomial(len(n),np.full(len(n),1/len(n)),10000).astype(float)
 def ci(a):return np.round([a.mean(),*np.quantile(w@np.bincount(y,weights=a)/(w@np.bincount(y)),[.025,.975])],4).tolist()
 py=np.load(p/'source.npz')['py'];eq=py[top]==y[:,None];cnt=x[:,:,4];ap=100*x[:,:,2];r={};bad=cnt[:,6]==0
 for col in [1,6,17]:
  e=cnt[:,col]==0;idx=top[e,col];l=py[idx];c=np.bincount(l.astype(int)+len(n)*y[e].astype(int),minlength=len(n)**2);a=np.argsort(-c,kind='stable')[:8];r[M[col]]=dict(n=int(e.sum()),confusion=[(n[t//len(n)],n[t%len(n)],int(c[t]))for t in a],unique_photo=len(set(idx.tolist())),wrong1=int((~eq[:,col]).sum()))
 for j in [1,13,14,17]:
  d=ap[:,6]-ap[:,j];p1=d.clip(min=0);p2=d.clip(max=0);q=~h[:,0]&v;lost=(cnt[:,j]==0)&~bad;new=(cnt[:,j]>0)&bad;r[M[j]+'_vs_dot']=dict(dot_win=ci(p1),dot_loss=ci(p2),dot_net=ci(d),when_missed=ci(q*d),fractions=[int(g.sum())for g in [lost,new,new & (cnt[:,j]>=100),lost & (cnt[:,6]>=100)]])
 s=R/'linear'/str(k);a=np.concatenate([np.load(f)['x'] for f in sorted(s.glob('[0-9]*.npz'))]).astype(float);r['LS_truncation']=dict(delta_hits=ci(a[:,1,4]-a[:,0,4]),d200=ci(100*(a[:,1,2]-a[:,0,2])),dprimary=ci(100*(a[:,1,0]-a[:,0,0])),up200_downall=int(((a[:,1,2]>a[:,0,2])&(a[:,1,0]<a[:,0,0])).sum()))
 (p/'tail.json').write_text(json.dumps(r,indent=1));print(k,r['DRoute'],r['CRoute_vs_dot'],r['LS_truncation'])
