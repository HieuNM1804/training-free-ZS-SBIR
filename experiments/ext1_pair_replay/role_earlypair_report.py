from .role_readspread_report import p,d,sha,np,W

def main():
    r=np.load(d/'native_support.npz');g=r['g'];s=r['s'];y=g[s]
    b,z=[np.load(d/('role_'+l+'mated.npz')) for l in 'bn']
    assert np.array_equal(b['pick'],z['pick'])
    X=np.column_stack([r['B'][:,0],r['N'][:,0],b['B24'],z['N24'],b['V22'],b['V23'],b['V24']]).astype(float)
    for k in (22,20):
        u=b['V'+str(k)][:,0];a=[];ys=[];count=0
        for j in np.unique(s):
            ix=np.where(s==j)[0];h,t=np.where(u[ix,None]>u[ix][None,:])
            if not len(h):continue
            a.append((X[ix[h]]-X[ix[t]]).mean(0));ys.append(g[j]);count+=len(h)
        print(k,count,len(a));a=np.array(a);ys=np.array(ys)
        E=np.array([a[ys==i].mean(0) for i in range(25)])
        for name,x in zip(('B','Z','Bsk','Bph','Zsk','Zph','S22','P22','S23','P23','S24','P24','AttSk','AttPh','MlpSk','MlpPh'),np.column_stack((E,E[:,8:10]-E[:,6:8],E[:,10:12]-E[:,8:10])).T):
            v=100*(W@x);print(name,'%.5f [%.5f, %.5f]'%(v[0],*np.quantile(v[1:],[.025,.975])),(x>0).sum())
if __name__=='__main__':main()
