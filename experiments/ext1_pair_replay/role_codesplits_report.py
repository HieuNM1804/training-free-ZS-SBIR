from .role_leader_report import d,p,sha,np,r,y

def report():
    a=np.load(d/'role_b1atoms.npz');x=a['atoms'][0,:,:,0].astype(float);src=r['s'];g=r['g'];ids=np.unique(src)
    assert a['ref']==sha(d/'native_support.npz') and a['code']==sha(p.with_name('role_b1atoms.py'))
    q=np.load(d/'role_bsignmap.npz')['idx'];h=x[y,q[:,0]];f=r['B'][:,0].astype(float)
    print('free pick',round(x[y[:,None],q].max(1).mean()*100,6),'full',round(f.mean()*100,6))
    codes=[np.unique(q[:,:i],axis=0,return_inverse=True)[1].reshape(-1) for i in (1,2)];rows=[]
    for seed in range(42,92):
        fold=np.full(len(g),-1);rng=np.random.default_rng(seed)
        for j in range(25):fold[rng.permutation(ids[g[ids]==j])]=np.arange(100)%2
        data=[]
        for z in codes:
            ap=h.copy();seen=np.zeros(len(y),bool)
            for side in (0,1):
                mask=fold[src]==side;c=np.bincount((25*z+y)[~mask],minlength=25*(1+z.max())).reshape(-1,25)
                m=mask&(c.sum(1)[z]>0);seen|=m;ap[m]=x[y[m],(c@x).argmax(1)[z[m]]]
            data.append((ap,seen))
        (A,ok),(B,I)=data;assert (ok|~I).all();delta=B-A
        rows.append([A.mean(),B.mean(),I.mean(),delta.mean(),delta[I].mean(),delta[~I].mean(),(delta*I).mean(),(delta*~I).mean()])
    print('one, two, coverage, diff, seen, unseen, weighted seen, weighted unseen')
    print(np.round(100*np.quantile(rows,[.025,.5,.975],axis=0),5))
    print('wins',np.sum(np.array(rows)[:,3:]>0,axis=0))
if __name__=='__main__':report()
