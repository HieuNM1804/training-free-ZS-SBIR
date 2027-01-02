"""Compare same-source and same-stroke orientation contrasts, no labels used by score()."""
import time,itertools
from focus_encode import read,visual,Images,load,paths
from direct_core import init,save,features,post,labels,verified,interval,t,np
from direct_verify import replay
from ranking_depth import measure

BASE=('fp','p376')


def score(u,m,H,P,T):
    # n x 2 orientations x 2 readouts x d
    s=u[:,:,0].flatten(0,1)@H.T
    r=post(u[:,:,1].flatten(0,1).double(),T)@P.T
    out={}
    for l,(k,sc) in enumerate(zip(BASE,[s,r])):
        a,b=sc[::2],sc[1::2]
        out[k]=a
        out[k+'_flip']=b
        out[k+'_mean']=(a+b)*.5
        for h,tag in enumerate(['M','F']):
            flip=m[:,1,l,h]<m[:,0,l,h]
            out[k+'_'+tag]=t.where(flip[:,None],b,a)
    return out


def check(j,v,T,ref,n=12):
    _,g,_,q,_=paths('sketchy_'+j)
    def batch(files,idx):
        ds=Images([files[i] for i in idx])
        return t.stack([ds[i] for i in range(len(idx))]).cuda()
    def fn(qq,gg):
        _,u,a=read(v,batch(q,qq))
        h,_,b,_=visual(v,batch(g,gg))
        return score(u,a,h,post(b.double(),T),T)
    qi=np.linspace(0,len(q)-1,n,dtype=int).tolist()
    gi=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    s=ref(qi)
    hi=[int(i) for k in BASE for i in s[k+'_M'].argmax(1)]
    alone=[fn([i],[u]) for i,u in zip(qi,gi)]
    a=fn(qi,gi)
    b=fn(qi[::-1]+qi[:3],hi+gi[::-1]+gi)
    c=fn(qi,hi+gi)
    d=fn(qi+qi[::-1],gi)
    result={}
    for k in s:
        single=t.stack([p[k][0,0] for p in alone])
        errors=[a[k].diag()-single,a[k]-s[k][:,gi],a[k]-b[k][:n,2*n:3*n].flip([0,1]),
                a[k]-b[k][:n,3*n:].flip(0),a[k][:3]-b[k][n:,3*n:],a[k]-c[k][:,2*n:],
                c[k]-s[k][:,hi+gi],a[k]-d[k][:n],a[k]-d[k][n:].flip(0)]
        mx=max(float(x.abs().max()) for x in errors)
        assert mx<2e-4,(k,mx)
        result[k]=dict(error=mx,higher=int((s[k][:,hi].max(1).values>s[k][:,gi].diag()).sum()))
    return result


def within_source(files,y,Z,m,ap):
    groups={}
    for i,f in enumerate(files):
        groups.setdefault((f.parent.name,f.stem.rsplit('-',1)[0]),[]).append(i)
    sid,i,j=np.array([(k,i,j) for k,ls in enumerate(groups.values()) for i,j in itertools.combinations(ls,2)]).T
    assert np.array_equal(y[i],y[j])
    E,flat,mass=Z.T
    M,F=m[:,0,:].T
    smooth=(flat[i]==flat[j])&(abs(E[i]-E[j])<=1)
    amounts=np.maximum(mass[i],mass[j])<=1.1*np.minimum(mass[i],mass[j])
    summary={}
    for key,ok in dict(all=i!=j,flat=flat[i]==flat[j],matched=smooth,strict=smooth&amounts).items():
        stats={}
        for tag,a in dict(D=M-E,M=M,E=E,F=F,amount=mass).items():
            sel=ok&(a[i]!=a[j])
            if not sel.any():continue
            _,first,g=np.unique(sid[sel],return_index=True,return_inverse=True)
            x,z=i[sel],j[sel]
            labels=y[x[first]]
            direction=np.sign(a[x]-a[z])
            diff=(ap[x]-ap[z])*direction
            means=np.bincount(g,diff)/np.bincount(g)
            stats[tag]=dict(n=len(diff),sources=len(labels),classes=len(np.unique(labels)),
                change=interval(means,labels))
        summary[key]=stats
    return summary


def balanced(x,d,y):
    # Higher AP with lower x, balance actual winners of original and reflected.
    a,b=d>0,d<0
    if not (a.any() and b.any()):return None
    _,yc=np.unique(y,return_inverse=True)
    n=yc.max()+1
    w=np.random.default_rng(42).multinomial(n,np.full(n,1/n),10000)
    out=[]
    for ok in [a,b]:
        win=50*(1-np.sign(x[ok])*np.sign(d[ok]))
        num=np.bincount(yc[ok],win,minlength=n)
        den=np.bincount(yc[ok],minlength=n)
        s=w@den
        assert (s>0).all()
        out.append(np.r_[win.mean(),(w@num)/s])
    r=(out[0]+out[1])/2
    return [float(r[0]),*np.quantile(r[1:],[.025,.975]).tolist()]


def transfer(m,x,z,y):
    da=z[:,0]-x[:,0]
    M,F=(m[:,1]-m[:,0]).T
    results={}
    for name,delta,keep in [('M',M,M!=0),('F',F,F!=0),('same',M,M*F>0),('opposite',M,M*F<0)]:
        if not keep.any():continue
        e=da[keep]
        a=delta[keep]
        results[name]=dict(n=len(e),pct_flip=float(100*(a<0).mean()),ties=int((e==0).sum()),
              inc=interval(e*np.sign(a),y[keep]),acc=balanced(a,e,y[keep]))
    results['M_all']=balanced(M,da,y)
    results['F_all']=balanced(F,da,y)
    return results


@t.inference_mode()
def run(v,j):
    start=time.monotonic()
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    P=post(B.double(),T)
    file,flip='focus'+j+'.npz','mirror'+j+'.npy'
    for f,name in [(file,'focus_encode'),(flip,'mirror_encode')]:
        hashes[f]=verified((f,name))
    z=np.load(file)
    m=t.tensor(z['focus'],device=T.device)
    u=t.stack([t.stack([F,Q],1),t.tensor(np.load(flip),device=T.device)],1)
    ck=check(j,v,T,lambda qi:score(u[qi],m[qi],H,P,T))
    names,L,Y,pi=labels(j)
    rows={}
    ranks={k:t.empty(len(Y),len(L),dtype=t.float32) for k in ck}
    for i in range(0,len(Y),384):
        sl=slice(i,i+384)
        for k,s in score(u[sl],m[sl],H,P,T).items():
            a,r=measure(s[:,pi],L,Y[sl],True)
            ranks[k][sl]=r
            rows.setdefault(k,[]).append(a)
    rows={k:t.cat(a) for k,a in rows.items()}
    a={k:r[:,[int(j)-1,int(j)+1,4,5,11]].numpy() for k,r in rows.items()}
    y=Y.cpu().numpy()
    files=paths('sketchy_'+j)[3]
    detail={}
    for idx,k in enumerate(BASE):
        x,b=a[k],a[k+'_flip']
        dist=z['focus'][:,:,idx,:]
        a[k+'_uniform']=(x+b)/2
        a[k+'_best']=np.where((b[:,0]>x[:,0])[:,None],b,x)
        for i,postfix in enumerate(['_M','_F']):
            expected=np.where((dist[:,1,i]<dist[:,0,i])[:,None],b,x)
            assert np.allclose(a[k+postfix],expected,atol=1e-8,rtol=0)
        source=within_source(files,y,z['inputs'],dist,x[:,0])
        transfer_test=transfer(dist,x,b,y)
        vs={c:interval(a[k+'_M'][:,0]-a[k+c][:,0],y) for c in ('','_F','_uniform','_mean','_best')}
        detail[k]=dict(source=source,orient=transfer_test,delta=vs,
                       oracle=interval(a[k+'_best'][:,0]-x[:,0],y))
        print(j,k,source['matched']['M'],transfer_test['M_all'],vs['_mean'])
    kd=replay(j,rows,ranks,L,Y)
    metrics={k:r.mean(0).tolist() for k,r in a.items()}
    save('focus_grade',j,dict(detail=detail,kd=kd,metrics=metrics,workers=9,check=ck,inputs=hashes,
         seconds=time.monotonic()-start,peak=t.cuda.max_memory_allocated(),device=t.cuda.get_device_name()))


if __name__=='__main__':
    init()
    v=load()
    for j in '12':run(v,j)
    print('DONE')
