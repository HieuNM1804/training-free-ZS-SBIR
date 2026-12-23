from .role_gaprun_report import np,p,sha,d,summary

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];z=[];ref=np.load(d/'role_nrenew.npz')['a']
    for j,k in enumerate('bn'):
        a=np.load(d/('role_'+k+'tripcost.npz'));m=a['a'];v=m[:,:64].reshape(-1,4,16)
        assert a['code']==sha(p.with_name('role_btripcost.py')) and a['dev']==str(j)
        assert a['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['ck']==r['ck']
        print(k,a['gpu']);assert m.shape==(14179,72) and np.isfinite(m).all()
        for b,t in enumerate('BWN'):
            np.testing.assert_array_equal(m[:,64+2*b:66+2*b],r[t][:,:2])
        for b in range(4):
            np.testing.assert_allclose(v[:,b,(np.arange(16)&(1<<b))>0].sum(1),1-m[:,64+2*b],atol=1e-6)
        z.append(v[:,:3,:8]+v[:,:3,8:])
        print('preMLP AP P100',m[:,-2:].mean(0)*100)
        e=1<<(2*j)
        for mask,txt in [(e,'unique'),(7,'common')]:
            summary(y,k+' early wins '+txt,v[:,2*j,mask])
    np.testing.assert_allclose(*z,atol=1e-10);v=z[0]
    b,w,n=v.transpose(1,2,0)
    for i,x in enumerate([b[1]+b[3],n[4]+n[6],b[5]+b[7],n[5]+n[7]]):np.testing.assert_allclose(x,ref[:,9+i],atol=1e-9)
    for key,u in zip('BWZ',[b,w,n]):
        for i in range(8):
            if i&(1<<'BWZ'.index(key)):summary(y,key+' '+str(i),u[i])
    for k,u in [('W sole cost minus saved',w[2]-n[5]),('W sole cost minus saved B',w[2]-b[5]),('agree right',w[2]),('disagree',w[3]-n[4]+w[6]-n[6]),('agree wrong',w[7]-n[5]-n[7]),('agree',w[2]+w[7]-n[5]-n[7])]:summary(y,k,u)
    np.testing.assert_allclose(w[2]+w[3]-n[4]+w[6]-n[6]+w[7]-n[5]-n[7],r['N'][:,0]-r['W'][:,0],atol=1e-6)
if __name__=='__main__':report()
