from report import *
meta,z=load();b=Bootstrap(z['class_ids']);t=z['path_data'][:,:,1:,:];R={}
for lab,ii in [('close',[0,2]),('wide',[1,3]),('all',[0,1,2,3])]:
 for j in [5,8]:
  d=t[:,6][:,ii].sum(1)-t[:,j][:,ii].sum(1);n=t[:,1][:,ii].sum(1)[:,0];name=lab+'-vs-'+MODES[j];r=R[name]=dict(num=n.sum(),exposure=100*t[:,1][:,ii,5].sum()/len(t))
  for k in [1,2]:r[str(k)]=b.ci(b.total(d[:,k]),b.total(n))
write('cell_contrasts.json',R)
