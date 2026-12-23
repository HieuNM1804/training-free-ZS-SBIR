from .role_readspread_report import p,d,sha,np,W

def main():
    r=np.load(d/'native_support.npz');g=r['g'];s=r['s'];b=np.load(d/'role_bmated.npz');u=b['V20'][:,0];X=[]
    for i,l in enumerate('bn'):
        name='role_'+l+'crosswrite';f=d/(name+'.npz');v=np.load(f)
        assert v['code']==sha(p.with_name(name+'.py')) and v['dev']==str(i) and v['base']==sha(d/'native_support.npz')
        assert np.array_equal(b['pick'],v['pick'])
        for k in ('22','23'):assert np.array_equal(b['V'+k][:,i],v[k+k][:,0])
        print(name,sha(f));X.append(np.stack([v[k] for k in ('2222','2223','2322','2323')],1))
    X=np.stack(X,1).astype(float);a=[];ys=[];count=0
    for j in np.unique(s):
        ix=np.where(s==j)[0];h,t=np.where(u[ix,None]>u[ix][None,:])
        if not len(h):continue
        a.append((X[ix[h]]-X[ix[t]]).mean(0));ys.append(g[j]);count+=len(h)
    print(count,len(a));a=np.array(a);ys=np.array(ys)
    E=np.array([a[ys==i].mean(0) for i in range(25)])
    for key,m in [('sketch',E[:,0]),('photo',E[:,1]),('difference',E[:,1]-E[:,0])]:
        A,B,C,D=m.transpose(1,0,2)
        for name,x in [('pre',A),('post',D),('query',(C-A+D-B)/2),('candidate',(B-A+D-C)/2),('interaction',D-B-C+A),('queryLast',D-B),('candidateLast',D-C)]:
            v=100*(W@x);q=np.quantile(v[1:],[.025,.975],axis=0)
            print(key,name,' '.join('%.5f [%.5f, %.5f] %d'%row for row in zip(v[0],q[0],q[1],(x>0).sum(0))))
if __name__=='__main__':main()
