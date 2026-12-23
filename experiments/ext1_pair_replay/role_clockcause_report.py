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
        v=read('sign' if i==0 else 'mean')
        for key in ['sx','sy']:assert v[key]==h[key]
        b,base,_=h['sums'].transpose(1,0,2)
        a,x,y,z=v['sums'].transpose(1,0,2)
        np.testing.assert_allclose(a,base,atol=1e-6,rtol=0)
        assert np.isfinite(v['sums']).all()
        ci('baseline',b);ci('aligned',a);ci('aligned gain',a-b)
        if not i:
            np.testing.assert_allclose(z,m['sums'][:,1],atol=1e-6,rtol=0)
            cnt,e,f=v['stats'];assert cnt%2==0 and 0<cnt<17100*600 and 0<e<f
            print('pair fraction and energy',cnt/(17100*600),e/f)
            items=[('opp exchange',x),('same exchange',y),('full exchange',z),('loss',a-z),('opp share',(a-x+y-z)/2),('same share',(a-y+x-z)/2),('opp minus half',(y-x)/2)]
        else:
            items=[('sketch only',x),('photo only',y),('neither',z),('neither gain',z-b),('sketch gain',x-b),('photo gain',y-b),('aligned vs neither',a-z),('interaction',a-x-y+z)]
        for k,w in items:ci(k,w)
if __name__=='__main__':main()
