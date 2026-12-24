from report import *
meta,z=load();b=Bootstrap(z['class_ids']);ap=z['ap_all'].astype(float)*100;src=z['path_data'][:,:,0];R={}
for j,k in enumerate(MODES):
    u=ap[:,j];d=u-ap[:,1];g=src[:,j,4]-src[:,1,4];same=z['class_ids'];mean=lambda x:b.total(x)/b.weight
    rate=lambda x:b.ci(b.total(x.astype(float)))
    spread=(u-mean(u)[same])**2-(ap[:,1]-mean(ap[:,1])[same])**2
    ids=np.array([s.rsplit('-',1)[0] for s in z['sketches']]);_,rev,n=np.unique(ids,return_inverse=True,return_counts=True);assert len(n)==2500
    avg=lambda x:(np.bincount(rev,x)/n)[rev]
    sibling=(u-avg(u))**2-(ap[:,1]-avg(ap[:,1]))**2
    a=R[k]=dict(var=rate(spread),source_var=rate(sibling),oppose=rate((g>0)&(d<0)),gain=rate(np.maximum(d,0)),harm=rate(np.minimum(d,0)),fail20=rate((u<20).astype(float)-(ap[:,1]<20)))
    if j in (0,2,5,6,8,10,13):print(k,[(key,round(v['mean'],4),np.array(v['ci95']).round(4)) for key,v in a.items()])
write('spread.json',R)
