from .role_tailword_report import np,p,d,data,sha,summary


def report():
    r=np.load(d/'native_support.npz');g=r['g'];common=np.logical_and.reduce([data(k,True)[3]>=0 for k in 'BN'])
    for k in 'BN':
        y,_,q,ids,size,_=data(k,True);tag='role_'+k.lower();o=np.load(d/(tag+'fixedrank.npz'))
        assert o['code']==sha(p.with_name('role_bfixedrank.py')) and o['caller']==sha(p.with_name(tag+'fixedrank.py'))
        assert o['ref']==sha(d/'native_support.npz') and o['dev']==str(int(k=='N')) and np.array_equal(o['ids'],ids)
        T=np.load(d/(tag+'selecttime.npz'))['idx'];H=np.load(d/(tag+'weakcls.npz'))['idx']
        for j,I in enumerate([*T,H]):
            target=ids[y];i,h=np.nonzero(I==target[:,None]);assert np.array_equal(h+1,o['q'][i,j])
            assert len(i)==sum((o['q'][:,j]<=33)&(target>=0))
        for role,lab in [('q',y),('g',g)]:
            z=o[role];valid=ids[lab]>=0;assert z.shape==(len(lab),3) and (z[~valid]==0).all() and z[valid].min()>=1 and z.max()<=size
            print(k,role,'valid',sum(valid),'common',sum(common[lab]))
            for note,view in [('full',valid),('common',common[lab]),('before',(z[:,1]>=11)&(z[:,1]<=32)),('after',(z[:,2]>=11)&(z[:,2]<=32))]:
                b=z[view].astype(float);c=lab[view];print(note,len(c),'top1',np.round(100*(b==1).mean(0),3),'mrr',np.round(100*(1/b).mean(0),3))
                summary(c,'MLP MRR',1/b[:,2]-1/b[:,1]);summary(c,'logrank gain/100',np.log(b[:,1]/b[:,2])/100)
                if note in ('full','common'):
                    summary(c,'MLP top1',1.*(b[:,2]==1)-(b[:,1]==1));summary(c,'attn MRR',1/b[:,1]-1/b[:,0])


if __name__=='__main__': report()
