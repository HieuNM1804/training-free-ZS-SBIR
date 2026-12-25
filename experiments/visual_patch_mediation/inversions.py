"""Post hoc accounting on the actual FP and Both rankings, with KD tie bounds."""
from report import load, Bootstrap, write, np
m,z=load(); b=Bootstrap(z['class_ids']); ci=lambda v:b.ci(b.total(v))
J=z['joint'].sum(1); T=z['pair_changes'][:,m['pairs'].index([6,1])];d=T[:,0]-T[:,1]
lo=np.maximum(J[:,0].sum(1),J[:,:,0].sum(1)+d)
hi=np.minimum(J[:,:2].sum((1,2)),J[:,:,:2].sum((1,2))+d)
assert (lo<=hi).all() and (lo>0).all() and (lo>d).all()
# Total inversion mass is 100 - AP on the 0..100 scale.
L0,L1=100*(1-z['ap_all'][:,[1,6]].astype(float)).T;delta=L0-L1
parts=[]
for n in [lo,hi]:
    a=L0/n;g=L1/(n-d); qty=d*(a+g)/2; cost=(2*n-d)*(a-g)/2
    np.testing.assert_allclose(qty+cost,delta,atol=1e-10);parts.append(qty)
u,v=np.min(parts,0),np.max(parts,0)
# Changes counted using positive ranks in FP for both sides of each inversion.
y=T[:,2]-T[:,3];w=T[:,6]-T[:,7]
assert (d-y+y-w+w==d).all()
res=dict(n=len(d),ties_uncertain=int(sum(hi>lo)),uncertainty=int((hi-lo).max()),net=int(d.sum()),
    net_by_fp_rank=[int(x.sum()) for x in (d-y,y-w,w)],ap_change=ci(delta),
    count_lower=ci(u),count_upper=ci(v),weight_lower=ci(delta-v),weight_upper=ci(delta-u))
for label,mask in [('net_win',d>0),('win_ap_loss',(d>0)&(delta<0)),('loss_ap_win',(d<0)&(delta>0))]:
    ii=np.flatnonzero(mask);i=ii[np.argsort(delta[ii],kind='stable')[len(ii)//2]]
    res[label]=dict(n=int(mask.sum()),net=int(d[mask].sum()),contribution=ci(mask*delta),
        example=dict(query=int(i),id=str(z['sketches'][i]),net=int(d[i]),AP0=100-L0[i],AP1=100-L1[i]))
write('geometry.json',res);print(res)
