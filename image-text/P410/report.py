from audit import *
rows=[['split','metric','mean','low','high']];data=[];ids={}
for k,n in enumerate((14179,12694)):
 z=np.load(A.parent/f'P376/{k}.npz');s=z['scores'].astype(float)*100;y=z['y'];assert len(s)==n and np.isfinite(s).all()
 m=json.loads((A.parent/f'P350/residual350a/{k}/done.json').read_text());names=m['names'];j=np.array([ids.setdefault(name,len(ids)) for name in names])[y]
 d=s[:,:,2]-s[:,:,0];data.append((j,d));u,v,w=d.T
 for name,t in [('APall',u),('AP200',v),('P200',w),('cut',v-u)]:
  r=[k+1,name,*ci(t,y)[:3]];rows.append(r);print(*r)
rng=np.random.default_rng(42);L=len(ids);weights=rng.exponential(size=(10000,L));means=[]
for j,d in data:
 n=np.bincount(j,minlength=L);sums=np.array([np.bincount(j,t,minlength=L) for t in d[:,:2].T]).T
 means.append(np.vstack([d[:,:2].mean(0),(weights@sums)/(weights@n)[:,None]]))
u,v=means[0].T;w,x=means[1].T;cut=(v-u+x-w)/2;split=(w-u+x-v)/2
assert np.allclose(cut+split,x-u)
for tag,t in [('cut',cut),('split',split),('observed',x-u)]:
 r=['joint_Bayesian',tag,t[0],*np.percentile(t[1:],[2.5,97.5])];print(*r);rows.append(r)
table(A/'cut.csv',rows)
