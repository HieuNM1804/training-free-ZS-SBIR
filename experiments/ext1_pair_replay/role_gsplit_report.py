"""Decompose instance diagnostics using source IDs only after retrieval."""
from .role_leader_report import d,p,sha,np,r,ci,y

def report():
    src=r['s'];ids=np.unique(src);lc=np.bincount(r['g'][ids])[y]-1;other=np.bincount(r['g'])[y]-1-lc
    print('queries, photos, linked, range',len(src),len(r['g']),len(ids),lc.min(),lc.max(),other.min(),other.max())
    for dev,k in enumerate('bn'):
        ref=np.load(d/f'role_{k}gentropy.npz');parts=[]
        for key in ['gpair','gsplit']:
            f=d/f'role_{k}{key}.npz';a=np.load(f);parts.append(a)
            assert a['code']==sha(p.with_name(f'role_b{key}.py')) and a['ref']==sha(d/'native_support.npz')
            assert a['ev']==r['ev'] and a['ck']==r['ck'] and str(a['dev'])==str(dev)
            assert a['err']<2e-6 and all(a['file'+j]==ref['file'+j] for j in 'qg')
            print(k,key,a['gpu'],sha(f))
        pair,split=parts;values=[]
        for key in ['base','q','g','full']:
            A,B,X,Y=split[key].T;assert np.array_equal(A,lc) and np.array_equal(B,other)
            assert (A>0).all() and (B>0).all() and (0<=X).all() and (X<=2*A).all() and (0<=Y).all() and (Y<=2*B).all()
            v=(X+Y)/(2*(A+B));assert np.max(abs(v-ref[key][:,2]))<1e-7
            u=pair[key].T;assert np.isfinite(u).all() and u.min()>=0 and u.max()<=1
            if dev:assert np.array_equal(u[0],u[2])
            values.append(np.stack([v,X/(2*A),Y/(2*B),X/(2*(A+B)),Y/(2*(A+B)),u[0],u[1],u[-1]]))
        base,q,g,full=values
        print('base, sketch, photo, both',np.round(np.array(values).mean(2)*100,5))
        for i,l in enumerate(['all','linked','unlinked','part L','part U','solo','pair','logpair'][:7+dev]):ci(l,g[i],q[i])
        ci('interaction',g[2]-q[2],g[1]-q[1]);ci('photo L',g[1],base[1]);ci('photo U',g[2],base[2])
if __name__=='__main__':report()
