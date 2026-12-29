from audit import *
r=[['experiment','split','subset','measure','alt','n','base','control','base_minus_control','lo','hi','wins','nc']];ch=[]
for task in ['744']:
 for k in range(2):
  z=np.load(f'p{task}{k}.npz');o=np.load(f'../P726/p733{k}.npz');p=np.load(f'../P376/{k}.npz');idx=np.r_[z['idx'],z['extra']];y=z['y'];v=z['v'].astype('f8')*100
  assert np.isfinite(v).all() and np.array_equal(y,p['y'][idx]) and all(np.array_equal(z[key],o[key])for key in ('gallery','psha','qsha','idx','extra','y','model')); assert z['gram']<1e-5
  if k:assert rseed==z['rotation']
  else:rseed=z['rotation']
  if task=='744':assert z['cov']<1e-6 and np.allclose(v[:,[0,3,4]],100*np.load(f'../P726/p742kd{k}.npz')['v'][:,[0,3,4]],atol=.00002)
  err=abs(v[:,0,0]-o['scores'][:,0,1]*100);print(task,k,err.max(),err.mean()); assert err.mean()<.01;ch.append([task,k+1,z['gram'],float(z['cov']) if task=='744'else '',err.mean(),err.max(),z['checks'].mean()*100,z['checks'].max()*100,str(rseed)])
  m=p['scores'][idx,:2][:,:,[0,1,3]].max((1,2))<.5;pilot=np.arange(len(y))<len(z['idx']);assert m.sum()==[345,377][k]
  for label,g in [('all',y>=0),('other3',m),('pilot',pilot),('repeat',~pilot),('other3repeat',m&~pilot),('rest',~m)]:
   for i,key in enumerate(['AP','pair','P200','largest']):
    for j,arm in enumerate(['base','negative','matched','cosine','cov']):
     if j==0:continue
     a,b=v[g,0,i],v[g,j,i];row=[task,k+1,label,key,arm,int(g.sum()),a.mean(),b.mean(),*ci(a-b,y[g])[:5]];r.append(row)
     if label in ('all','other3') and i<2 and (j==2 or (j==1 and task=='744')):print(k+1,label,key,arm,np.round(row[6:11],3))
table(A/'orientation.csv',r);table(A/'verify744.csv',[['task','split','gram','cov','mean','max','gpu_avg','gpu_peak','R'],*ch])
