"""Match group maximum across independent stored partitions, Ext-1."""
from .role_tailgroup_report import np,d,sha,p,data,stat

def replay(k):
    y,ok,q,ids,size,a=data(k,True);ix=np.arange(len(y));c=ids[y]
    w=np.load(d/f'role_{k.lower()}writepredict.npz')
    assert w['code']==sha(p.with_name('role_bwritepredict.py')) and w['ref']==a['ref'] and w['ck']==a['ck']
    L,A,grp,head,valid=[],[],[],[],[]
    for seed in (43,44):
        z=k+str(seed);l=w[z][:,:,0];g=np.random.default_rng(seed).permutation(size)%16
        assert np.array_equal(l.argmax(1),g[q[:,0]])
        v=np.ones(l.shape,bool);v[ix[:,None],g[q]]=False
        valid.append(v);grp.append(g);L.append(l);A.append(a[z][:,1:17]);head.append(g[c])
    shared=np.bincount(16*grp[0]+grp[1],minlength=256).reshape(16,16)
    def contrast(i,target,neg=False):
        j=1-i;t=grp[i][target];peak=L[i][ix,t];eq=L[j]==peak[:,None];r=eq.argmax(1)
        u=ok&valid[i][ix,t]&valid[j][ix,r]&(r!=grp[j][target])&(eq.sum(1)==1)
        u&=((L[i]==peak[:,None]).sum(1)==1)
        if neg:
            for a0 in (0,1):
                b=grp[a0][target];u&=valid[a0][ix,b]&(b!=head[a0])
            u&=(r!=head[j])
        overlap=(shared if i==0 else shared.T)[t,r];u&=overlap>0
        return np.where(u,A[j][ix,r]-A[i][ix,t],np.nan),overlap
    for i in (0,1):
        x,h=contrast(i,c);b=np.isfinite(x);t=head[i]
        other=valid[i]&(L[i]>L[i][ix,t,None]);n=other.sum(1)
        stronger=np.where(ok&(n>0),(A[i]*other).sum(1)/n.clip(min=1)-A[i][ix,t],np.nan)
        null=np.stack([contrast(i,l,True)[0] for l in ids if l>=0]);nulln=np.isfinite(null).sum(0)
        print(k,43+i,'overlap',np.round(np.quantile(h[b],[0,.5,1]),2),'stronger',n[ok].sum())
        yield x,stronger,np.where(nulln>0,np.nansum(null,0)/nulln.clip(min=1),np.nan)

def summary(y,name,x):
    m=np.isfinite(x);print(name,m.sum(),len(np.unique(y[m])),stat(y,m,x) if m.any() else 'empty')

def report():
    for k in 'BN':
        y=data(k)[0];raw=np.array(list(replay(k)))
        means=[]
        for j,name in enumerate(['peak','strong','null']):
            rows=raw[:,j];cnt=np.isfinite(rows).sum(0);z=np.where(cnt>0,np.nansum(rows,0)/cnt.clip(min=1),np.nan)
            for seed,x in zip((43,44),rows):summary(y,name+str(seed),x)
            summary(y,name,z);summary(y,name+' twice',np.where(cnt==2,z,np.nan));means.append(z)
        summary(y,'peak-null',means[0]-means[2]);summary(y,'peak when null available',np.where(np.isfinite(means[2]),means[0],np.nan))

if __name__=='__main__':report()
