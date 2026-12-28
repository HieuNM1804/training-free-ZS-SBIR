from audit import *
rows=[['split','role','group','window','n','active','err','right','fix','break','tie_bad','tie_good','net_min','sim_lo','sim_hi','net_max','map_diff','ap_lo','ap_hi']]
for f,h in json.loads((A/'locked.json').read_text()).items():assert sha(A/f)==h
for k in range(2):
 z=np.load(A/f'{k}.npz');b=np.load(A.parent/f'P376/{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}');j=m['indices'];v=z['ap'].astype(float)*100;h=(b['ranks'][j]>32).all(1);s=z['pairs'].astype(float);assert np.array_equal(y,z['y']) and np.array_equal(y,b['y'][j]);print('shapes',x.shape,s.shape,v.shape,'dd',abs(v[:,0]-v[:,4]).max(),'err',z['err'])
 assert abs(v[:,:4]-b['scores'][j,k,:].astype(float)*100).max()<1e-4
 assert s.shape==(len(y),2,23,6) and (s[:,0]<=s[:,1]).all() and (s.sum(3)<=10000).all()
 assert np.all(s[:,:,:,:3].sum(3).ptp(2)==0) if hasattr(s,'ptp') else np.all(np.ptp(s[:,:,:,:3].sum(3),axis=2)==0)
 print('p350 drift',abs(x[:,1:24,0]-v[:,4:]).max());assert abs(x[:,1:24,0]-v[:,4:]).max()<.002
 for group,mask in [('all',y>=0),('hard',h)]:
  _,iy=np.unique(y[mask],return_inverse=True);cnt=np.bincount(iy);C=len(cnt);r=np.random.default_rng(42).integers(C,size=(10000,C));bc=np.stack([(r==t).sum(1) for t in range(C)],1)
  for w,win in enumerate(('joint','DD')):
   f=s[mask,w,1:];d=f[:,:,0]-f[:,:,4]-f[:,:,5];u=d+f[:,:,2]+f[:,:,5];cs=np.zeros((C,22));np.add.at(cs,iy,d);draw=(bc@cs)/(bc@cnt)[:,None];mu=d.mean(0);width=np.quantile(abs(draw-mu).max(1),.95);ii=mu.argmax();print(k+1,group,win,'best index',ii+1,'interval',mu[ii],width,'active',sum(f[:,0].sum(1)>0),'lo count',sum(mu>=width))
   for t in range(22):
    stat=f[:,t,:].mean(0);apd=v[mask,5+t]-v[mask,4];name=('att','mlp')[t%2]+str(1+t//2).zfill(2)
    row=[k+1,name,group,win,int(mask.sum()),int((f[:,t].sum(1)>0).sum()),stat[:3].sum(),stat[3:].sum(),stat[0],stat[4],stat[2],stat[5],mu[t],mu[t]-width,mu[t]+width,u[:,t].mean(),*ci(apd,y[mask])[:3]];rows.append(row)
   print('optimistic max',u.mean(0).max(),'conservative positive',int((mu>0).sum()),'best AP',np.max((v[mask,5:]-v[mask,4:5]).mean(0)))
table(A/'pairs.csv',rows)
