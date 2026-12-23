"""Check standalone native-vocabulary replay and deletion control using only saved results."""
from .role_readspread_report import p,d,sha,np,W

def main():
    def get(stem):return np.load(d/(stem+'.npz'))
    r=get('native_support');a=get('role_zsingle');s=get('role_zminus');h=get('role_metricshift')
    for v,name in [(a,'role_zsingle'),(s,'role_zminus')]:
        for key in ['ck','cache','ev']:assert v[key]==r[key]
        assert v['seed']==42 and v['code']==sha(p.with_name(name+'.py'))
        print(name,sha(d/(name+'.npz')),v['gpu'])
    assert s['ref']==sha(d/'native_support.npz') and a['metric']==s['metric']
    for k in ('g','s'):np.testing.assert_array_equal(a[k],r[k])
    assert a['ids']==sha(p.with_name('native_ids.npy'))
    np.testing.assert_array_equal(a['x'][:,:2],r['N'][:,:2])
    y=r['g'][r['s']];n=np.bincount(y);np.testing.assert_array_equal(n,h['n'])
    assert len(r['g'])==17100 and len(y)==14179 and len(n)==25
    def by(v):return np.stack([np.bincount(y,w) for w in v.T],axis=1)*100
    B,W0,P,U,_,Z=h['sums']*100
    E=by(s['x'][:,:4]);N=by(a['x']);nn=get('native_ties')['N'];ee=s['x'][:,4:]
    for tag,b,x in [('E',ee,s['x']),('N',nn,a['x'])]:
        assert (b[:,0]<=x[:,0]+1e-6).all() and (x[:,0]<=b[:,1]+1e-6).all()
        print(tag,'tie bounds',100*b.mean(0))
    for label,v in zip(['B1','W0','product','E','N'],[B,W0,P,E,N]):print(label,'AP P100 AP200 P200',v.sum(0)/len(y))
    for k,t in [('N-E',N-E),('N-B1',N-B),('N-W0',N-W0),('N-product',N-P),('U-N',U-N),('z-U',Z-U),('z-N',Z-N)]:
        u=(W@t)/(W@n)[:,None];lo,hi=np.quantile(u[1:],[.025,.975],axis=0)
        print(k,' '.join('%+.5f [%.5f, %.5f] %d/25'%row for row in zip(u[0],lo,hi,(t>0).sum(0))))
    for j in a['examples']:
        k=str(j);print(j,a['names'][y[j]],'AP',round(float(a['x'][j,0]*100),4),'ranks',a['ranks'+k])
if __name__=='__main__':main()
