"""P113b. Post-hoc contrasts on the exact same triplets. Never compute scores here."""
from report import *

def conditional(meta,z,b):
    raw=z['path_data'];t=raw.sum(1);q=t[:,0]
    s=t[:,1:17];u=t[:,17:33]
    assert np.all(s[:,:,0]>=u[:,:,0]) and np.all(s[:,:,6]>=u[:,:,6])
    for x in (s,u):
        assert not x[:,[1,2,6],:4].any()
    np.testing.assert_allclose(s[:,1,7],0)
    pairs=meta['pairs'];out={}
    for name,h,w in [('joint',s,q[:,5]),('persistent',u,q[:,7]),('other',s-u,q[:,5]-q[:,7])]:
        assert w.min()>-1e-9
        def ratio(v):return b.ci(b.total(v),b.total(w))
        def stat(v):return b.ci(b.total(v))
        row=out[name]=dict(loss=stat(100*w),raw={},KD_credit_at_FP_ranks={},strict_credit_at_FP_ranks={})
        for i,k in enumerate(MODES):
            row['raw'][k]=ratio(h[:,i,5]);row['KD_credit_at_FP_ranks'][k]=stat(100*h[:,i,7]);row['strict_credit_at_FP_ranks'][k]=stat(100*h[:,i,1])
            if i>1:
                fixed=z['pair_changes'][:,pairs.index([i,1]),0];assert (fixed>=h[:,i,6]).all()
        for field,j in [('margin',5),('win',1)]:
            y=h[:,:,j]
            r=row[field]={}
            for prefix,Q,P,B in [('block',7,8,4),('mlp',9,10,5)]:
                a=y[:,1]-y[:,Q];c=y[:,P]-y[:,B];d=y[:,1]-y[:,P];e=y[:,Q]-y[:,B]
                r[prefix]=dict(sketch=ratio((a+c)/2),photo=ratio((d+e)/2),coupling=ratio(a-c),total=ratio(y[:,1]-y[:,B]))
            for domain,k,v,joint in [('sketch',11,12,7),('photo',13,14,8)]:
                r[domain]=dict(key=ratio((y[:,1]-y[:,k]+y[:,v]-y[:,joint])/2),value=ratio((y[:,1]-y[:,v]+y[:,k]-y[:,joint])/2),coupling=ratio(y[:,1]+y[:,joint]-y[:,k]-y[:,v]))
    write('conditional.json',out)
if __name__=='__main__':
    meta,z=load();conditional(meta,z,Bootstrap(z['class_ids']))
