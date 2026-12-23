from .role_leader_report import d,p,sha,np,r,y,ci

def report(h):
    k='b' if h in 'VBW' else 'n';path=d/f'role_{k}affine.npz';a=np.load(path);ref=np.load(d/f'role_{k}project.npz')
    assert a['ref']==sha(d/'native_support.npz') and a['code']==sha(p.with_name('role_baffine.py'))
    assert a['ck']==r['ck'] and a['ev']==r['ev'] and str(a['dev'])==str(int(k=='n'))
    assert a['err']<2e-6 and all(a['file'+j]==ref[j] for j in 'qg')
    x=np.stack([a[h+str(i)] for i in range(5)]).astype(float)
    assert x.shape==(5,len(y),3) and np.isfinite(x).all()
    if h in 'BWN':assert np.array_equal(x[4,:,:2],np.load(d/f'role_{k}cycleword.npz')[h+'0'][:,:2])
    elif h=='V':assert np.max(abs(x[4][:,[0,2]]-ref['1'][:,:2]))<1e-6
    else:
        once=np.load(d/'role_blnshift.npz')['once'];twice=np.load(d/'role_nlnshift.npz')['twice']
        assert np.array_equal(once,x[4])
        assert np.max(abs(twice[:,[0,2]]-ref['6'][:,:2]))<1e-6
        print('second normalization max AP AUC difference',abs(once-twice).max(0))
    A,C,G,B,F=x;gamma=((G-C)+(F-B))/2;beta=((B-C)+(F-G))/2
    assert abs(C-A+gamma+beta-(F-A)).max()<1e-10
    print(h,sha(path),'error',float(a['err']))
    print('AP P100 source-AUC',np.round(x.mean(1)*100,6))
    for j in [0,2]:
        for name,z in [('center',C-A),('gamma',gamma),('beta',beta),('no_gamma',B-F),('no_beta',G-F),('interaction',F-G-B+C)]:ci(name+str(j),z[:,j],np.zeros(len(y)))
if __name__=='__main__':
    for h in 'VPBWN':report(h)
