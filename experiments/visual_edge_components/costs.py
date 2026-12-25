"""Additional after-scoring test. Separate repairs and harms in fixed groups."""
import numpy as np
import report as r

def compare(meta,z,g):
    y=z['class_ids'];bs=r.Bootstrap(y);m=meta['modes']
    assert g.dtype==bool and g.sum()==2291 and len(g)==14179
    out={};h=z['hits200'].astype(float)
    for tag,sub in [('hard',g),('remaining',~g),('full',np.ones_like(g))]:
        block=out[tag]={}
        def ci(v):return bs.ci(bs.total(v*sub),bs.total(sub.astype(float)))
        for i,j in [(6,5),(6,13),(6,11),(6,4),(5,4),(11,4),(5,12)]:
            a=z['pair_changes'][:,meta['pairs'].index([i,j])].astype(float)
            f,b,_,_,e,l=a.T[:6]
            np.testing.assert_array_equal(e-l,h[:,i]-h[:,j])
            block[m[i]+'-'+m[j]]=dict(fixed=ci(f),broken=ci(b),net=ci(f-b),entered=ci(e),left=ci(l),delta_hits=ci(e-l),net_old_top200=ci((f-a[:,2])-(b-a[:,3])),net_old_after1000=ci(a[:,6]-a[:,7]))
    return out
if __name__=='__main__':
    f=r.D.parent/'P184/group.npy';assert r.sha(f.read_bytes())=='91656b46c8e355f60401ec6792eb060b0ca2f51de591df45c6b21289d70aa5d0'
    meta,z=r.load();data=compare(meta,z,np.load(f));r.write('interaction.json',dict(secondary=True,net_per_query=data))
    for k,row in data.items():print(k,[(key,round(v['net']['mean']),round(v['delta_hits']['mean'],2))for key,v in row.items()])
