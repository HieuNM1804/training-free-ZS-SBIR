from .role_readspread_report import p,d,sha,np,W

def main():
    r=np.load(d/'native_support.npz');n=np.bincount(r['g'][r['s']]);assert len(r['g'])==17100 and n.sum()==14179
    for i,l in enumerate('bn'):
        name='role_'+l+'hubcap';f=d/(name+'.npz');v=np.load(f);a=v['sums']
        assert v['code']==sha(p.with_name(name+'.py')) and v['ev']==r['ev'] and v['dev']==str(i) and v['base']==sha(d/'native_support.npz')
        assert v['prev']==sha(d/('role_'+l+'crosshub.npz')) and v['err']<1e-5 and v['mae']<1e-7
        assert np.all(a[:,1:]>=a[:,:1]) and np.all(a[:,1]>=a[:,2])
        print(name,sha(f),v['err'],v['mae'])
        for k,x in zip(('base','one','two','rand','excess'),(a[:,0],a[:,1]-a[:,0],a[:,2]-a[:,0],a[:,3]-a[:,0],a[:,1]-a[:,3])):
            z=100*(W@x)/(W@n);print(k,'%.5f [%.5f, %.5f]'%(z[0],*np.quantile(z[1:],[.025,.975])),(x>0).sum())
if __name__=='__main__':main()
