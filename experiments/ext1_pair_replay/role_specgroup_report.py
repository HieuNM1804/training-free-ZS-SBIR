from .role_b1spectrum_report import read,decompose,test
from .role_gaprun_report import np,p,d,sha,summary
from .role_tailgroup_report import data

def report():
    test();y,_,_,ids,_,_=data('B',True);r=np.load(d/'native_support.npz')
    states=np.concatenate([read('role_b1spectrum'+s,i)[1] for i,s in enumerate(['','_w'])],1).astype(float)
    np.testing.assert_array_equal(y,r['g'][r['s']]);w=ids[y]>=0
    np.testing.assert_array_equal(states[0,0],r['B'][:,0]);np.testing.assert_array_equal(states[3,3],r['W'][:,0])
    components,cross=decompose(states.reshape(2,2,2,2,-1));gain=states[3,3]-states[0,0]
    print('covered',sum(w),'missing',sum(~w))
    for key,a in zip(['gain','q-order','q-level','g-order','g-level','q-order x g-level','q-order x g-order'],[gain,*components,cross[0,1],cross[0,0]]):
        est=[]
        for mask in (w,~w):
            summary(y[mask],key,a[mask]);n=np.unique(y[mask]);h=np.bincount(y[mask])[n];v=np.bincount(y[mask],weights=a[mask])[n]
            ix=np.random.default_rng(42+len(n)).integers(len(n),size=(5000,len(n)))
            est.append(v[ix].sum(1)/h[ix].sum(1))
        print('difference',key,np.round(np.array([a[w].mean()-a[~w].mean(),*np.quantile(est[0]-est[1],[.025,.975])])*100,4))
if __name__=='__main__':report()
