from .role_readspread_report import p,d,np,sha,W

def main():
    r=np.load(d/'native_support.npz');s=r['s'];g=r['g'];n=np.bincount(s);u=np.where(n>1)[0];lab=g[u]
    assert len(s)==14179 and len(g)==17100 and len(u)==2499
    for k in 'BWN':
        f=d/('role_'+('n' if k=='N' else 'b')+'exchangetop.npz');v=np.load(f);a,b=v['a'],v['b'];T=v[k+'top']
        assert v['code']==sha(p.with_name('role_bexchangetop.py')) and v['ref']==sha(d/'native_support.npz') and v['ck']==r['ck'] and v['dev']==str(int(k=='N'))
        assert np.all(a<b) and np.all(s[a]==s[b]) and len(set(zip(a,b)))==len(a)==sum(n*(n-1)//2)
        np.testing.assert_array_equal(T,r[k+'qt'] if k!='B' else np.load(d/'role_bnoun.npz')['idx'])
        x=v[k];err=abs(x[:,0]-r[k][np.r_[a,b],0]);print(k,len(a),sha(f),'mae/max',err.mean(),err.max());assert err.mean()<2e-5
        assert x.shape==(2*len(a),3) and x.min()>=0 and x.max()<=1.000001
        A,B=np.split(x,2);same=T[a]==T[b];assert np.array_equal(A[same,0],A[same,1]) and np.array_equal(B[same,0],B[same,1])
        def stat(tag,h):
            avg=np.bincount(s[a],weights=h)[u]/(n[u]*(n[u]-1)/2);v=np.bincount(lab,weights=avg);den=np.bincount(lab);ci=100*(W@v)/(W@den)
            print(tag,np.round([ci[0],*np.quantile(ci[1:],[.025,.975])],4),sum(v>0))
        sign=np.sign(A[:,0]-B[:,0]);stat('original',abs(A[:,0]-B[:,0])/2)
        stat('net minus control',(A[:,1]+B[:,1]-A[:,2]-B[:,2])/2)
        stat('absolute gap decrease',(abs(A[:,0]-B[:,0])-abs(A[:,1]-B[:,1]))/2)
        stat('gap decrease minus control',(abs(A[:,2]-B[:,2])-abs(A[:,1]-B[:,1]))/2)
        stat('mean positive change',((A[:,1]-A[:,0]).clip(0)+(B[:,1]-B[:,0]).clip(0))/2)
        stat('mean negative change',((A[:,0]-A[:,1]).clip(0)+(B[:,0]-B[:,1]).clip(0))/2)
        for j in [1,2]:
            da=A[:,j]-A[:,0];db=B[:,j]-B[:,0];net=(da+db)/2;delta=(db-da)*sign/2
            for name,t in [('low',net+delta),('high',net-delta),('net',net),('closure',delta),('after',abs(A[:,j]-B[:,j])/2),('reversal',(A[:,j]-B[:,j])*sign<0)]:stat(str(j)+name,t)
if __name__=='__main__':main()
