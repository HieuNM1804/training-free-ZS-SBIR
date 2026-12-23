"""Normalize between-reader agreement by observed variation of each reader."""
from .role_readspread_report import p,d,np,sha,W

def main():
    r=np.load(d/'native_support.npz');s=r['s'];g=r['g'];ref=d/'role_nidloss.npz';l=np.load(ref);a,b=l['a'],l['b'];j=s[a];ap={};n={};top={}
    for i,k in enumerate('bn'):
        f=d/f'role_{k}idnorm.npz';v=np.load(f);print(k,sha(f),v['gpu'])
        assert v['ref']==sha(ref) and v['code']==sha(p.with_name('role_bidnorm.py')) and v['dev']==str(i) and v['ck']==r['ck']
        for h in ('N' if i else 'BW'):
            ap[h]=np.load(d/f'role_{k}idloss.npz')[h];n[h]=v[h];top[h]=np.load(d/f'role_{k}exchangetop.npz')[h+'top']
            assert n[h].min()>-1e-7 and n[h].max()<1.000001
    for k in ['BN','BW','WN']:
        x,y=k;u=l[k+'same'];z=(u[a]+u[b])/2-l[k+'diff']
        assert np.all(abs(z)<=np.sqrt(n[x]*n[y])+1e-7)
        dist=sum(abs(ap[h][a]-ap[h][b]) for h in k);idx=np.lexsort((dist,j));near=np.zeros(len(j),bool)
        near[idx[np.r_[True,np.diff(j[idx])!=0]]]=True
        same=(top[x][a]==top[x][b])&(top[y][a]==top[y][b])
        for name,m in [('all',j>=0),('near',near),('same',same)]:
            ids,cnt=np.unique(j[m],return_counts=True);c=g[ids];den=W@np.bincount(c,minlength=25)
            def agg(v):
                t=np.stack([np.bincount(c,weights=np.bincount(j[m],weights=w)[ids]/cnt,minlength=25) for w in v[m].T],1)
                return (W@t)/den[:,None]
            avg=agg(z);scale=np.sqrt(agg(n[x])*agg(n[y]));corr=avg/scale
            print(k,name,len(ids),sum(m),'scale',np.round(100*scale[0],4))
            o=100*np.c_[corr,corr[:,1]-corr[:,0]]
            print(np.round(np.vstack([o[0],np.quantile(o[1:],[.025,.975],0)]),4))
if __name__=='__main__':main()
