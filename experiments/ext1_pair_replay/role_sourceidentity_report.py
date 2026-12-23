"""Within-class source specificity from frozen top names. No scoring changes."""
from .role_readspread_report import np,p,d,W,sha

def load(k):
    r=np.load(d/'native_support.npz');stem='role_'+k.lower()
    a,b,c,e=[np.load(d/(stem+tag+'.npz')) for tag in ('signmap','leader','exchangemass','noun')]
    for x,key in [(a,'signmap'),(b,'leader'),(c,'exchangemass')]:
        assert x['ref']==sha(d/'native_support.npz') and x['ck']==r['ck']
        assert x['code']==sha(p.with_name('role_b'+key+'.py'))
    q,g=a['idx'],b[k+'id']
    assert np.array_equal(q[:,0],c[k+'top']) and np.array_equal(q[:,0],e['idx'])
    assert (q[:,0]!=q[:,1]).all() and (g[:,0]!=g[:,1]).all()
    if k=='N':assert np.array_equal(g[:,0],r['Ngt'])
    return q,g,r['s'],r['g']

def calc(a,b,src,m):
    # Histograms of sketch names by source, and binary photo membership.
    n=np.bincount(src);h=np.zeros((len(n),m));f=h.copy()
    for x,y in zip(a.T,b.T):
        np.add.at(h,(src,x),1);f[np.arange(len(n)),y]=1
    u=h/n[:,None];cross=u@f.T;self_=u@u.T;mask=~np.eye(len(n),dtype=bool)
    same=(h*(h-1)).sum(1)/(n*(n-1))
    return np.array([same.mean(),self_[mask].mean(),cross.trace()/len(n),cross[mask].mean()])/a.shape[1],cross

def perm(x,s,m,cross,rng):
    n=np.bincount(s);l=len(n);w=1/n[s];B=5000
    idx,j=np.triu_indices(len(s),1);ok=s[idx]==s[j];i,j=idx[ok],j[ok]
    v=2/(n[s[i]]*(n[s[i]]-1)*l);off=2*w[i]*w[j];di=w@w
    chance=np.empty((2,B));base=np.arange(l)
    for z in range(0,B,100):
        a=rng.permuted(np.tile(x,(100,1)),axis=1)
        match=a[:,i]==a[:,j];within=match@v
        sums=np.bincount((a+np.arange(100)[:,None]*m).ravel(),weights=np.tile(w,100),minlength=100*m).reshape(100,m)
        between=((sums*sums).sum(1)-di-match@off)/(l*(l-1))
        shuffle=rng.permuted(np.tile(base,(100,1)),axis=1);hit=cross[base,shuffle].sum(1)
        chance[0,z:z+100]=within-between
        chance[1,z:z+100]=(hit-cross.sum()/l)/(l-1)
    return chance

def stats(key,x):
    b=100*(W@x);print(key,np.round([b[0],*np.quantile(b[1:],[.025,.975])],5),sum(x>1e-12))

def report():
    diffs=[];pv=[]
    for k in 'BN':
        q,g,s,y=load(k);tr=np.flatnonzero(np.bincount(s)>=2);rng=np.random.default_rng(42)
        assert len(tr)==2499 and len(q)==14179 and len(g)==17100
        obs=[];null=[]
        for c in range(25):
            idx=tr[y[tr]==c];j=np.flatnonzero(np.isin(s,idx));src=np.searchsorted(idx,s[j]);assert (idx[src]==s[j]).all()
            names,inv=np.unique(np.vstack((q[j],g[idx])),return_inverse=True);m=len(names)
            a,b=np.split(inv.reshape(-1,2),[len(j)])
            base,cross=calc(a[:,:1],b[:,:1],src,m)
            assert np.isclose(base[2],np.mean([np.mean(a[src==i,0]==x) for i,x in enumerate(b[:,0])]))
            null.append(perm(a[:,0],src,m,cross,rng));obs.append([base,calc(a,b,src,m)[0]])
        obs=np.array(obs);diff=obs[:,:,::2]-obs[:,:,1::2];diffs.append(diff)
        rand=np.mean(null,axis=0);pv.extend((1+(rand>=diff[:,0].mean(0)[:,None]-1e-12).sum(1))/5001)
        print(k,'same other QQ QG',np.round(100*obs.mean(0),5),'null',np.round(100*np.quantile(rand,[.025,.975],axis=1),5))
        for t in range(2):
            for i,key in enumerate(['QQ','QG']):stats(str(t+1)+key,diff[:,t,i])
            stats(str(t+1)+'QQ-QG',diff[:,t,0]-diff[:,t,1])
    o=np.argsort(pv);adj=np.maximum.accumulate(np.array(pv)[o]*np.arange(4,0,-1)).clip(max=1)
    print('p Holm BQQ BQG NQQ NQG',np.round(adj[o.argsort()],6))
    for t in range(2):
        for j,key in enumerate(['QQ','QG']):stats(str(t+1)+key+' N-B',(diffs[1]-diffs[0])[:,t,j])
if __name__=='__main__':report()
