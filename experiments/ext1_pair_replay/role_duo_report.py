from .role_readspread_report import p,d,sha,np,W

def main():
    def data(k):
        a=np.load(d/('role_'+k+'.npz'))
        assert a['code']==sha(p.with_name('role_'+k+'.py')) and a['ev']==r['ev']
        if 'dev' in a:assert a['ref']==sha(d/'native_support.npz')
        print(k,sha(d/('role_'+k+'.npz')),a['err'])
        return a
    def ci(label,x,total):
        u=(W@x)/(W@total)[:,None];lo,hi=np.quantile(u[1:],[.025,.975],0)
        print(label,' '.join('%+.5f [%.5f, %.5f] %d/25'%row for row in zip(u[0],lo,hi,(x>0).sum(0))))
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];n=np.bincount(y);assert len(n)==25 and n.sum()==14179
    h=data('ncross');assert h['ref']==sha(d/'role_nfactor.npz') and h['err'].max()<1e-5
    a,b,c,z=h['sums'].transpose(1,0,2)*100
    for k,x in zip(['BB','BN','NB','NN','photo','sketch','photo beyond half'],[a,b,c,z,(b-a+z-c)/2,(c-a+z-b)/2,(b-c)/2]):ci(k,x,n)
    h=data('foil');assert h['dev']=='0' and h['err']<1e-9
    print('rank and null energy',h['rank'],h['null'])
    a,b,c,z=h['sums'].transpose(1,0,2)*100
    for k,x in zip(['soft','soft P','duel','duel P','soft diff','duel diff','duel-soft'],[a,b,c,z,a-b,c-z,c-a]):ci(k,x,n)
    h=data('nrival');assert h['dev']=='1' and h['err'].max()<1e-6
    a,b=h['sums'].transpose(1,0,2);assert np.allclose(a[:,0],b[:,0]);print('inversions',h['pairs'])
    for k,x in zip(['correct','wrong','delta'],[a,b,a-b]):ci(k,np.c_[x[:,1:],x[:,1]-x[:,2]],a[:,0])
    for i,key in enumerate(['nearconf_b','nearconf']):
        v=data(key);assert v['err']<1e-5 and v['dev']==str(i)
        loss,w,s,lo,hi,win=v['sums'].T
        np.testing.assert_allclose(loss,np.bincount(y,1-r[['B','N'][i]][:,0].astype(float)),atol=.001)
        ci('coverage',w[:,None],loss);ci('S and deltas',np.c_[s,s-lo,s-hi,win],w)
if __name__=='__main__':main()
