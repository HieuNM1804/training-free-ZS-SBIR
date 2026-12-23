from .role_readspread_report import p,d,sha,np,W

def main():
    r=np.load(d/'native_support.npz');g=r['g'];y=g[r['s']];n=np.bincount(y)
    assert n.sum()==14179 and len(g)==17100
    def ci(label,x):
        z=100*(W@np.bincount(y,weights=x))/(W@n)
        print(label,'%.6f [%.6f,%.6f]'%(z[0],*np.quantile(z[1:],[.025,.975])),(np.bincount(y,weights=x)>0).sum())
    for i,k in enumerate('bn'):
        name='role_'+k+'cycleword';f=d/(name+'.npz');v=np.load(f)
        assert v['code']==sha(p.with_name(name+'.py')) and v['ev']==r['ev'] and v['ref']==sha(d/'native_support.npz')
        assert v['dev']==str(i) and v['pv']==r['b1'] and v['ck']==r['ck']
        w=v['w'];assert w.shape==((601,32875)[i],) and w.min()>0 and w.max()<=1
        assert np.array_equal(v['order'],np.random.default_rng(42).permutation(len(w)))
        print(name,sha(f),v['gpu'],np.quantile(w,[0,.1,.5,.9,1]),'saturated',(w>.99).mean())
        for k in ('BW','N')[i]:
            a,u,b=[v[k+str(j)].astype(float) for j in range(3)]
            for h in [a,u,b]:assert h.shape==(14179,4) and h.min()>=0 and h.max()<=1.000001
            diff=abs(a[:,:2]-r[k][:,:2]);print(k,'replay',diff.max(),diff.mean());assert diff.max()<5e-5 and diff.mean()<2e-7
            for j,t in enumerate(['base','method','shuffle']):
                h=(a,u,b)[j];print(t,100*h.mean(0))
                for side in ('q' if k=='B' else 'qg'):
                    tv=v[k+str(j)+side];assert tv.min()>=0 and tv.max()<=1.000001
                    if k!='B':print(side,'top sat',(w[r[k+side+'t']]>.99).mean())
                    print(side,'TV mean median',tv.mean(),np.median(tv))
            for t,h in [('gain',u-a),('vs shuffle',u-b)]:
                ci(t,h[:,0]);ci(t+' @200',h[:,2])
            ci('ceiling',np.maximum(0,u[:,0]-a[:,0]));ci('loss',np.minimum(0,u[:,0]-a[:,0]))
            if k=='B':continue
            gain=u[:,0]-a[:,0];top=r[k+'qt'];src=r['s']
            assert len(top)==len(src)==14179
            def ceiling(ids):
                _,inv=np.unique(ids,axis=0,return_inverse=True);inv=inv.reshape(-1)
                dd=np.bincount(inv,weights=gain);return 100*dd.clip(min=0).sum()/len(y)
            c0=ceiling(y);c1=ceiling(top);c2=ceiling(np.stack([top,y],axis=1));c3=ceiling(src);c4=100*gain.clip(min=0).mean()
            assert min(c2-c0,c2-c1,c4-c2,c4-c3)>-1.e-9
            print('Oracle class,top,both,source,individual',np.round([c0,c1,c2,c3,c4],6))
            for field,keys in [('class',y),('top',top)]:
                _,ids=np.unique(keys,return_inverse=True)
                _,groups=np.unique(np.stack([ids,src],axis=1),axis=0,return_inverse=True);groups=groups.reshape(-1)
                other=np.bincount(ids,weights=gain)[ids]-np.bincount(groups,weights=gain)[groups]
                known=np.bincount(ids)[ids]>np.bincount(groups)[groups]
                assert np.max(abs(other[~known]),initial=0)<1e-9
                print('same',field,'coverage',known.mean(),'gain other source',100*np.mean(gain*(known & (other>0))))
if __name__=='__main__':main()
