from .role_readspread_report import p,d,sha,np,W

def read():
    f=np.load(d/'role_ztrace.npz')
    b=np.load(d/'role_zwinner.npz')
    for k in ('ck','seed','ref','cache','ev','nt','rm','gpu','g','src'):
        np.testing.assert_array_equal(f[k],b[k])
    np.testing.assert_array_equal(f['ap'],b['baseline'][:,0])
    for k,n in [('sk','role_b1trace'),('ph','role_b1trace_photo')]:
        assert f[k]==np.load(d/(n+'.npz'))['states']
    for k,n in [('code','role_ztrace'),('wb','role_writebind')]:
        assert f[k]==sha(p.with_name(n+'.py'))
    assert f['errs'].max()<1.e-6 and f['paired'].shape==(25,2,5,2,25)
    assert np.count_nonzero(np.bincount(f['src'])==1)==1
    return f

def main():
    f=read()
    print(sha(d/'role_ztrace.npz'),f['pairs'],f['errs'])
    print('full loss, overlap, net extra, norm sq',f['sums'].sum(0))
    for j in range(2):
        n=f['budget'][:,j,0]
        a,b,c,h,y=f['paired'][:,j].transpose(1,0,2,3)
        def emit(key,u):
            est=(W@u.reshape(25,-1))/(W@n)[:,None]
            lo,hi=np.quantile(est[1:],[.025,.975],axis=0)
            for m in range(len(lo)):
                print(key,m,'%.5f [%.5f,%.5f]'%(est[0,m],lo[m],hi[m]),sum(u.reshape(25,-1)[:,m]>0))
        print('exclude source',j,'paired loss',n.sum())
        emit('overlap',f['budget'][:,j,1])
        for key,u in zip(['self','repeat','within','across','photo','repeat-self','photo-repeat','within-repeat','within-across'],[a,b,c,h,y,b-a,y-b,c-b,c-h]):
            emit(key,u[:,:,-1])
        emit('photo-2repeat+self',(y-2*b+a)[:,:,-1])
        for k,x in [('drawing',b-a),('domain',y-b)]:
            emit(k+' final attention',x[:,:,23]-x[:,:,22])
            emit(k+' final mlp',x[:,:,24]-x[:,:,23])
            emit(k+' block - half',x[:,:,24]/2-x[:,:,22])
            for l in range(25):
                emit(k+' step '+str(l),x[:,:,l])
if __name__=='__main__':main()
