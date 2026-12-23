"""Transitions observed after restoring photo magnitude. Ext-1, no omissions."""
from .role_tailmass_report import np,d,summary,rows
from .role_b1shape_report import read

def report():
    y,_,deep,b,_=rows('W');r=np.load(d/'role_b1channel.npz')
    F=np.concatenate([read(i,r)[1] for i in range(2)])[[5,7]]
    P=np.bincount(r['g'])[y];cnt=np.rint(F[:,:,3]*200).astype(int)
    assert np.allclose(cnt,F[:,:,3]*200) and np.array_equal(cnt==0,F[:,:,2]==0)
    head=F[:,:,2]*cnt/P;rest=F[:,:,0]-head
    diff,first,last=[x[1]-x[0] for x in (F[:,:,0],head,rest)]
    np.testing.assert_allclose(first+last,diff,atol=1e-12)
    print('min remainder',round(rest.min(),7))
    for name,m in [('deep',deep&b),('all',y>=0)]:
        print(name,m.sum(), 'means',np.round(F[:,m,0].mean(1)*100,5))
        for lab,v in [('delta',diff),('pos',diff.clip(min=0)),('neg',diff.clip(max=0)),('head',first),('tail',last)]:summary(y,lab,np.where(m,v,np.nan))
        for u,v in [(1,0),(0,1),(1,1),(0,0)]:
            mask=m&((cnt[0]>0)==u)&((cnt[1]>0)==v)
            assert mask.any();vals=np.stack([diff,first,last])[:,mask].sum(1)*100
            print(u,v,mask.sum(),sum(diff[mask]>0),'counts',np.median(cnt[:,mask],1),'subgroup',np.round(vals/m.sum(),6),'all',np.round(vals/len(y),6))
if __name__=='__main__':report()
