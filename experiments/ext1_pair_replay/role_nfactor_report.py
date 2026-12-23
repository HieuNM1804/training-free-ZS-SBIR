from .role_readspread_report import p,d,sha,np,W

def main():
    r=np.load(d/'native_support.npz');v=np.load(d/'role_nfactor.npz')
    for k in ['ck','cache','ev']:assert r[k]==v[k]
    assert v['seed']==42 and v['code']==sha(p.with_name('role_nfactor.py')) and v['ref']==sha(d/'native_support.npz')
    y=r['g'][r['s']];n=np.bincount(y);assert len(n)==25 and len(y)==14179 and len(r['g'])==17100
    np.testing.assert_array_equal(np.load(d/'role_zsingle.npz')['x'][:,:2],r['N'][:,:2])
    B,A,N,H=[x[:,:2].astype(float) for x in (r['B'],r['W'],r['N'],v['x'])]
    print('sha',sha(d/'role_nfactor.npz'),v['gpu'])
    for k,t in [('B1',B),('W0',A),('B1-native',H),('N',N),('B1 vocabulary',H-B),('dot vocabulary',N-A),('OI readout',A-B),('native readout',N-H),('interaction',(N-H)-(A-B))]:
        x=np.stack([np.bincount(y,j) for j in t.T],axis=1)*100
        u=(W@x)/(W@n)[:,None];lo,hi=np.quantile(u[1:],[.025,.975],axis=0)
        print(k,' '.join('%+.5f [%.5f, %.5f] %d/25'%row for row in zip(u[0],lo,hi,(x>0).sum(0))))
if __name__=='__main__':main()
