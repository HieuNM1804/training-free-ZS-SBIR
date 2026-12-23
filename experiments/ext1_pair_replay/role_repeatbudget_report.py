from .role_readspread_report import p,d,np,sha,W

def main():
    r=np.load(d/'native_support.npz');s=r['s'];g=r['g'];y=g[s];n=np.bincount(s);u=np.where(n>1)[0];lab=g[u]
    assert len(y)==14179 and len(g)==17100 and len(u)==2499
    def stat(tag,x,l=y):
        b=np.bincount(l);v=np.bincount(l,weights=x);ci=100*(W@v)/(W@b)
        print(tag,np.round([ci[0],*np.quantile(ci[1:],[.025,.975])],4),sum(v>0))
    bins=[np.where(s==i)[0] for i in u]
    for k in 'BWN':
        t=r[k][:,0].astype(float);w=np.load(d/'role_bnoun.npz')['idx'] if k=='B' else r[k+'qt'];print(k)
        def best(v):
            x=np.zeros(v.max()+1);np.maximum.at(x,v,t);return x[v]
        a=best(s);b=best(np.unique(np.stack((s,w),1),axis=0,return_inverse=True)[1].reshape(-1));c=best(y)
        assert np.all((b>=t)&(a>=b)&(c>=a))
        for tag,x in [('AP',t),('best source',a),('same top',b-t),('change top',a-b),('best source gain',a-t),('class minus source',c-a)]:stat(tag,x)
        rows=[]
        for h in bins:
            i,j=np.triu_indices(len(h),1);x=h[i];z=h[j];different=w[x]!=w[z];gain=abs(t[x]-t[z])/2
            assert np.isclose(np.maximum(t[x],t[z]).mean()-t[h].mean(),gain.mean())
            rows.append([gain.mean(),(gain*different).mean(),(gain*~different).mean(),different.mean(),np.mean(t[h]),max(t[h])])
        H=np.array(rows).T
        for tag,x in zip(['pair max gain','pair different','pair equal','fraction different','source AP','best AP by source'],H):stat(tag,x,lab)
        for cond,x in [('different share',H[1]),('equal share',H[2])]:
            v=100*(W@np.bincount(lab,weights=x))/(W@np.bincount(lab,weights=H[0]));print(cond,np.round([v[0],*np.quantile(v[1:],[.025,.975])],4))
if __name__=='__main__':main()
