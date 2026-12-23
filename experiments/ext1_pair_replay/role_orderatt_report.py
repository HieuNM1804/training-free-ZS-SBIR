from .role_readspread_report import p,d,np,sha,W

def main():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];cnt=W@np.bincount(y)
    assert len(y)==14179 and len(r['g'])==17100
    def ci(tag,x):
        v=np.bincount(y,weights=x);s=100*(W@v)/cnt
        print(tag,np.round([s[0],*np.quantile(s[1:],[.025,.975])],5),sum(v>0))
    for k in 'BN':
        f=d/('role_'+k.lower()+'orderatt.npz');a=np.load(f);print(k,sha(f))
        assert a['code']==sha(p.with_name('role_borderatt.py')) and a['ref']==sha(d/'native_support.npz')
        assert a['ev']==r['ev'] and a['ck']==r['ck'] and a['dev']==str(int(k=='N')) and a['states']==np.load(d/'role_b1trace.npz')['states']
        old=np.load(d/('role_'+k.lower()+'cycleword.npz'))[k+'0']
        print('max discrepancy',abs(a['0']-old).max());np.testing.assert_array_equal(a['0'],old)
        for j in '012':
            x=a[j].astype(float);assert x.shape==(14179,4) and x.min()>=0 and x.max()<1.000001
            change=a['change'+j];move=a['move'+j];assert move.min()>=0 and move.max()<=1.000001
            print(j,100*x.mean(0));ci('delta',x[:,0]-a['0'][:,0]);ci('changed winner',change);ci('TV',move)
            for m in (change,~change):
                if m.any():print('n, delta',m.sum(),100*(x[m,0]-a['0'][m,0]).mean())
if __name__=='__main__':main()
