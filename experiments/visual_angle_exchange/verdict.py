from report import *
def decide(meta,z,b):
    stats=lambda a:b.ci(b.total(a)); x=z['path_data'][:,3:];a=x.sum(1);d=z['path_data'][:,0]
    np.testing.assert_array_equal(a[:,:,1]+a[:,:,6],d[:,:,12]);np.testing.assert_array_equal(a[:,:,2]+a[:,:,7],d[:,:,13])
    np.testing.assert_allclose(a[:,:,4]+a[:,:,8],d[:,:,9],atol=1.e-9)
    np.testing.assert_allclose(a[:,:,13],d[:,:,10],atol=1.e-9)
    ap=100*z['ap_all'].astype(float);np.testing.assert_allclose(a[:,:,10]*100,ap-ap[:,1,None],atol=.0001)
    assert np.all(a[:,:,1:3]<=a[:,:,0:1]);out={};gates={};ds=[]
    for i,j in [(3,6),(7,4),(3,9),(10,8),(11,13),(14,12)]:
        k=MODES[i]+'-'+MODES[j];r=out[k]={};t=x[:,:,i]-x[:,:,j];s=100*t
        r['ap']=stats(ap[:,i]-ap[:,j]);r['net']=stats((s[:,:,4]-s[:,:,5]).sum(1));r['protect']=stats(-s[:,0,5]);ds.append(np.stack([(s[:,:,4]-s[:,:,5]).sum(1),-s[:,0,5]]))
        for l in (0,1,2):
            r[str(l)]=dict(fix=t[:,l,1].sum(),harm=t[:,l,2].sum(),net=stats(s[:,l,4]-s[:,l,5]),ap=stats(s[:,l,10]),old_loss=stats(x[:,l,1,14]*100))
        for h,n in enumerate(['FP','CLIP']):
            u=z['path_data'][:,h];v=u[:,i]-u[:,j];r[n]=b.ci(b.total(v[:,1]-v[:,2]),b.total(u[:,1,0]))
        if i in (3,7,10):gates[k]=bool(min(r[y]['ci95'][0] for y in ['protect','net'])>0)
    domain=(ds[0]+ds[1]-ds[4]-ds[5])/2
    dif=dict(net=stats(domain[0]),protect=stats(domain[1]));gates['photo']=bool(min(v['ci95'][0] for v in dif.values())>0)
    write('decision.json',dict(gates=gates,supported=all(gates.values()),domain=dif,comparisons=out));print(gates)
