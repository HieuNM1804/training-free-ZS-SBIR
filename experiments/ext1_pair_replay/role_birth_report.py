from .role_readspread_report import p,d,sha,np,W

def main():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];n=np.bincount(y)
    assert len(n)==25 and n.sum()==14179 and len(r['g'])==17100
    def ci(label,x):
        u=100*(W@x)/(W@n)[:,None];lo,hi=np.quantile(u[1:],[.025,.975],0)
        print(label,' '.join('%+.5f [%.5f, %.5f] %d/25'%row for row in zip(u[0],lo,hi,(x>0).sum(0))))
    for i,letter in enumerate('bn'):
        def read(k):
            name='role_'+letter+k;f=d/(name+'.npz');a=np.load(f)
            assert a['code']==sha(p.with_name(name+'.py')) and a['ev']==r['ev']
            assert a['ref']==sha(d/'native_support.npz') and a['dev']==str(i)
            print(name,sha(f));return a
        h=read('birth');m=read('clock')
        for v in ['sx','sy']:assert m[v]==h[v]
        print('error',h['err'],h['mae']);assert h['err'].max()<5e-5 and h['mae'].max()<2e-7
        b,a,c=h['sums'].transpose(1,0,2);same,ph,sk,both=m['sums'].transpose(1,0,2)
        np.testing.assert_allclose(same,a,atol=1e-6,rtol=0)
        ref=r[letter.upper()][:,:2].astype(float)
        exact=np.stack([np.bincount(y,x) for x in ref.T],1)
        ci('exact AP and P100',exact);ci('vs exact',a[:,:2]-exact)
        for key,v in [('replay',b),('aligned',a),('rotated',c),('delta',a-b),('vs rotation',a-c),('vs photo exchange',a-ph),('vs sketch exchange',a-sk),('vs both',a-both),('interaction',a-ph-sk+both)]:ci(key,v)
if __name__=='__main__':main()
