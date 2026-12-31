from pathlib import Path
import hashlib,numpy as np,json

def pair_stats(j,p,signals):
    a=p['ap'].astype(float);fp=a[:,0];v=a[:,1:];att=p['x'][:,0];ink=p['x'][:,1]>=.001
    n=len(v);r=np.arange(n);order=(-v).argsort(1,kind='stable');i,k,l=order[:,:3].T
    rk=(-att).argsort(1,kind='stable').argsort(1)+1;group=np.digitize(rk,[6,13,25])
    coords=np.indices((7,7)).reshape(2,-1).T-3;rad=abs(coords).max(1);dist=abs(coords[:,None]-coords[None,:]).max(2)
    eligible=(v[r,i]>v[r,k])&(v[r,k]>v[r,l])&(v[r,k]>fp)
    good10=(v[r,k]-fp)>=10
    c=(dist[i]==dist[i,k,None])&(rad[None,:]==rad[k,None])&(group==group[r,k,None])&(ink==ink[r,k,None]);c[r,k]=False
    assert not c[r,i].any() and not c[r,k].any()
    use=eligible&c.any(1);matched=r[use];assert len(matched)>0
    def overlap(ids,y):
        src=np.arange(49);s=signals[ids,:,i[ids],:].astype(float);t=signals[ids,:,y,:].astype(float)
        keep=(src[None]!=i[ids,None])&(src[None]!=y[:,None]);s*=keep[:,None];t*=keep[:,None]
        assert (s.sum(2)>0).all() and (t.sum(2)>0).all()
        return np.sqrt(s*t).sum(2)/np.sqrt(s.sum(2)*t.sum(2))
    orig=overlap(matched,k[matched]);row,col=np.where(c[use]);z=matched[row];ctrl=overlap(z,col)
    assert orig.max()<=1+1e-9 and ctrl.max()<=1+1e-9
    def avg(vals):return np.bincount(row,weights=vals)/np.bincount(row)
    dif=orig[row]-ctrl
    auc=np.stack([avg((d>0)+.5*(d==0)) for d in dif.T],axis=1)
    rankdiff=rk[matched,k[matched]]-avg(rk[z,col]);posdiff=dist[matched*0+i[matched],k[matched]]-avg(dist[i[z],col]);assert np.allclose(posdiff,0)
    rows=[]
    for name,keep in [('primary',np.ones(n,bool)),('gain10',good10)]:
        ok=keep[matched];cls,grp=np.unique(p['y'][matched][ok],return_inverse=True);K=len(cls)
        W=np.random.default_rng(42).multinomial(K,np.full(K,1/K),10000);den=W@np.bincount(grp)
        for typ,x in [('mass',auc[:,0]),('att',auc[:,1]),('advantage',auc[:,0]-auc[:,1]),('rankdiff',rankdiff),('APgap',v[matched,k[matched]]-avg(v[z,col]))]:
            d=x[ok];s=np.bincount(grp,weights=d);limits=np.quantile((W@s)/den,[.025,.975]);base=.5 if typ in ('mass','att') else 0
            rows.append([j,name,typ,int((eligible&keep).sum()),len(d),int((c[matched[ok]]).sum()),float(d.mean()),*limits.tolist(),int((s>base*np.bincount(grp)).sum()),K])
    return rows

if __name__=='__main__':
    results=[]
    for j in '12':
        f=Path(f'sources_{j}.npy');assert hashlib.sha256(f.read_bytes()).hexdigest() in Path('sources.log').read_text()
        g=Path(f'profile49_{j}.npz');assert hashlib.sha256(g.read_bytes()).hexdigest() in Path('profile49.log').read_text()
        p=np.load(g,allow_pickle=False);s=np.load(f,mmap_mode='r',allow_pickle=False);assert s.shape==(len(p['ap']),2,49,49)
        results.extend(pair_stats(j,p,s))
    print('RESULT',json.dumps(results,allow_nan=False))
