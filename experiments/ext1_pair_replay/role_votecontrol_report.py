"""Compare pairwise attention votes with global rank sums on the same alternatives."""
from .role_readspread_report import p,d,np,sha,W

def report(tag,id0,delta,maj,borda,logit,g):
    ids,cnt=np.unique(id0,return_counts=True)
    y=g[ids];print(tag,len(id0),len(ids));den=W@np.bincount(y,minlength=25)
    assert np.all(den>0)
    for name,val in [('majority vs logit',(maj-logit)*delta),('Borda vs logit',(borda-logit)*delta),('Borda vs majority',(borda-maj)*delta),('agreement',1.*(borda==maj))]:
        avg=np.bincount(id0,weights=val)[ids]/cnt
        z=np.bincount(y,weights=avg,minlength=25);ci=100*(W@z)/den
        print(name,np.round([ci[0],*np.quantile(ci[1:],[.025,.975])],5),sum(z>0))

def main():
    r=np.load(d/'native_support.npz');s=r['s'];g=r['g']
    for k in 'BN':
        stem='role_'+k.lower();f=d/(stem+'votecontrol.npz');v=np.load(f);old=d/(stem+'exchangemass.npz');b=np.load(old)
        assert v['ref']==sha(old) and v['code']==sha(p.with_name('role_bvotecontrol.py')) and v['dev']==str(int(k=='N'))
        assert v['states']==np.load(d/'role_b1trace.npz')['states'] and v['ck']==r['ck'] and v['err']<1e-5
        A,B=np.split(b[k],2);pick=A[:,3]<B[:,3];t=np.where(pick[:,None],A,B);x=v['data']
        np.testing.assert_array_equal(x[:,:3],t[:,3:])
        orig=np.load(d/(stem+'exchangevote.npz'))['data'];np.testing.assert_array_equal(x[:,4],np.sign(orig[:,4::2]).sum(1))
        mvp=np.load(d/(stem+'orderatt.npz'));print(k,sha(f),sum(v['chg']!=mvp['change1']))
        np.testing.assert_array_equal(v['chg'],mvp['change1'])
        mask=(x[:,0]-x[:,1])*.05>abs(x[:,1]-x[:,2]);u=np.where(pick,b['a'],b['b']);st=s[u]
        h=.5+.5*np.sign(x[:,4]);l=.5+.5*np.sign(x[:,1]-x[:,2]);rank=np.where(x[:,3]==0,l,.5+.5*np.sign(x[:,3]))
        report('privileged',st[mask],(t[mask,1]-t[mask,2])/2,h[mask],rank[mask],l[mask],g)
        q=np.load(d/(stem+'exchangetop.npz'))
        np.testing.assert_array_equal(b['a'],q['a']);np.testing.assert_array_equal(b['b'],q['b'])
        a1,a2=np.split(q[k],2);z=np.where(pick[:,None],a1,a2)
        own=v['own'];direct=.5+.5*np.sign(own[:,0]);bor=1.*(own[:,1]>=0)
        report('self same recipients',st[mask],(z[mask,0]-z[mask,2])/2,direct[u[mask]],bor[u[mask]],1.,g)
        i,ii=np.unique(np.r_[q['a'],q['b']],return_index=True);assert len(i)==14178;w=q[k][ii]
        report('self all repeats',s[i],w[:,0]-w[:,2],direct[i],bor[i],1.,g)
if __name__=='__main__':main()
