"""Paired within-source comparison of both loss marginals on Ext-1."""
from .role_readspread_report import p,d,np,sha,W

def main():
    r=np.load(d/'native_support.npz');s=r['s'];g=r['g'];ap={};top={}
    for i,k in enumerate('bn'):
        f=d/f'role_{k}idloss.npz';v=np.load(f);print(sha(f),v['gpu'])
        assert v['ref']==sha(d/'native_support.npz') and v['code']==sha(p.with_name('role_bidloss.py'))
        assert v['ck']==r['ck'] and v['dev']==str(i)
        for h in ('N' if i else 'BW'):
            ap[h]=v[h];top[h]=np.load(d/f'role_{k}exchangetop.npz')[h+'top']
            orig=abs(ap[h]-r[h][:,0]);baseline=np.load(d/f'role_{k}cycleword.npz')
            assert baseline['ev']==r['ev'] and baseline['ck']==r['ck']
            err=abs(ap[h]-baseline[h+'0'][:,0]).max()
            print(h,100*ap[h].mean(),err,v[h+'err'],sum(ap[h]==1),'native',orig.max(),sum(orig>1e-6))
            if h!='W':assert orig.max()<1e-6
            assert err<1e-6 and v[h+'err']<1e-12 and max(ap[h])<1
    a,b=v['a'],v['b'];j=s[a];n=np.bincount(s)
    assert (a<b).all() and np.array_equal(j,s[b]) and len(a)==len(np.unique(a*len(s)+b))==(n*(n-1)//2).sum()==35852
    def report(label,mask,x):
        ids,cnt=np.unique(j[mask],return_counts=True);y=g[ids];den=W@np.bincount(y,minlength=25)
        z=np.stack([np.bincount(y,weights=np.bincount(j[mask],weights=col)[ids]/cnt,minlength=25) for col in x[mask].T],1)
        out=(100*(W@z))/den[:,None];print(label,len(ids),mask.sum(),(z>0).sum(0))
        print(np.round(np.vstack([out[0],np.quantile(out[1:],[.025,.975],0)]),4))
    for k in ('BN','BW','WN'):
        x,y=k;t=v[k+'same'];base=(t[a]+t[b])/2;c=v[k+'diff'];z=base-c
        for q in (t,c):
            assert np.all(q>=0) and np.max(q)<1.000001 and np.all(q[:,1]<q[:,2]+1e-7)
        dist=sum(abs(ap[h][a]-ap[h][b]) for h in k);idx=np.lexsort((dist,j));near=np.zeros(len(j),bool)
        near[idx[np.r_[True,np.diff(j[idx])!=0]]]=True
        same=(top[x][a]==top[x][b])&(top[y][a]==top[y][b]);full=j>=0
        print(k,'pos neg class');report('actual',full,base);report('cross',full,c)
        print('pos neg class neg-class neg-pos')
        for name,m in [('all',full),('near',near),('same top',same),('other',~same)]:
            report(name,m,np.c_[z,z[:,1]-z[:,2],z[:,1]-z[:,0]])
if __name__=='__main__':main()
