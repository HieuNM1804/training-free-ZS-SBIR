"""Pair-specific choice of a lexical query by the FP response of that pair."""
from direct_core import features,post,labels,init,save,t,np,verified
from ranking_depth import measure,original
from template_retention import report
from fill_choice_encode import Inside,Images,load,cv2,altered,visual,paths,Path
from direct_word_matches import pairs
import time


def decide(s0,s1,f0,f1,h):
    take=(f1.double()-f0.double())@h.double().T>0
    return t.where(take,s1,s0),take


def pixel_check(j,v,T,F,G,Q,Z,H,P):
    _,g,_,q,_=paths('sketchy_'+j)
    def pixels(qi,gi):
        sketches=Inside([q[i] for i in qi])
        raw,a=[t.stack(z).cuda() for z in zip(*(sketches[k] for k in range(len(qi))))]
        f,u=visual(v,raw)[:2]
        b,w=altered(v,raw,a)
        photos=Images([g[i] for i in gi])
        rgb=t.stack([photos[k] for k in range(len(gi))]).cuda()
        h,_,p,_=visual(v,rgb)
        m=post(p.double(),T).T
        return decide(post(u.double(),T)@m,post(w.double(),T)@m,f,b,h)
    iq=np.linspace(0,len(q)-1,12,dtype=int).tolist()
    ie=((np.linspace(0,len(g)-1,12,dtype=int)+9)%len(g)).tolist()
    nx=len(iq)
    scores,mask=decide(post(Q[iq].double(),T)@P.T,post(Z[iq].double(),T)@P.T,F[iq],G[iq],H)
    high=scores.argmax(1).tolist()
    pair=[pixels([i],[k]) for i,k in zip(iq,ie)]
    bc=pixels(iq,ie)
    cc=pixels(iq[::-1]+iq[:3],high+ie[::-1]+ie)
    dc=pixels(iq,high+ie)
    ec=pixels(iq+iq[::-1],ie)
    result=dict(pairs=nx,strict_higher=int((scores.max(1).values>scores[:,ie].diag()).sum()),tolerance=2e-4)
    for k,ref in enumerate((scores,mask)):
        p=t.stack([z[k][0,0] for z in pair]).double()
        b,c,d,e=[x[k].double() for x in (bc,cc,dc,ec)]
        ref=ref.double()
        z=[p-b.diag(),b-ref[:,ie],b-c[:nx,nx:2*nx].flip([0,1]),
           b-c[:nx,2*nx:].flip(0),b[:3]-c[nx:,2*nx:],b-d[:,nx:],d-ref[:,high+ie],
           b-e[:nx],b-e[nx:].flip(0)]
        err=[float(x.abs().max()) for x in z]
        result['absolute' if k==0 else 'choice_change']=err
    return result


def tied(s,choice,pi,L,Y):
    ix=pairs(s['mean'][:,pi],L,Y)[:,0]
    i,k=pi[ix[:,:,0]],pi[ix[:,:,1]]
    row=t.arange(len(i),device=s['mean'].device)[:,None]
    def dx(a):return a[row,i]-a[row,k]
    m=s['mean']
    valid=ix[:,:,3].bool()&((m[row,i]/m[row,k]).log()<=.01)&(dx(s['p376'])*dx(s['white'])<0)
    same=choice[row,i]==choice[row,k]
    v=[dx(s[key]).sign() for key in s]
    return t.stack([valid,same,ix[:,:,2],*v],-1).cpu()


def grade(key,parts,y):
    z=t.cat(parts).numpy()
    u,cl=np.unique(y,return_inverse=True)
    w=np.random.default_rng(42).multinomial(len(u),np.ones(len(u))/len(u),10000)
    w=np.vstack([np.ones(len(u)),w])
    def ci(x):
        if not np.isfinite(x[0]):return [None]*3
        if not np.all(np.isfinite(x)):return [float(x[0]),None,None]
        return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]
    main=z[:,:,0].astype(bool)
    same=z[:,:,1].astype(bool)
    first=z[:,:,2].astype(bool)
    v=z[:,:,3:]
    out={}
    for label,ok in [('all',main),('same',main&same),('mixed',main&~same)]:
        scores=[]
        ns=[]
        for side in (True,False):
            k=ok&(first==side)
            ns.append(int(k.sum()))
            den=w@np.bincount(cl,weights=k.sum(1))
            votes=((50+50*v*(1 if side else -1))*k[:,:,None]).sum(1)
            sums=np.stack([np.bincount(cl,weights=a) for a in votes.T],1)
            scores.append(np.divide(w@sums,den[:,None],out=np.full((len(w),len(key)),np.nan),where=den[:,None]>0))
        a=(scores[0]+scores[1])*.5
        out[label]=dict(n=ns,queries=int(ok.any(1).sum()),accuracy={k:ci(x) for k,x in zip(key,a.T)},
                        gain={k:ci(a[:,key.index('test')]-x) for k,x in zip(key,a.T)})
    return out


@t.inference_mode()
def run(j,v):
    for _ in range(600):
        log=Path('fill_choice_encode.log').read_text()
        if 'fill_choice_encode_'+j+'.json ' in log:break
        if 'Traceback' in log:raise RuntimeError(log[-430:])
        time.sleep(2)
    else:raise TimeoutError(j)
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    P=post(B.double(),T)
    path='fill_choice'+j+'.npz'
    hashes[path]=verified((path,'fill_choice_encode'))
    with np.load(path) as data0:
        G,Z=t.tensor(data0['views'],device='cuda').unbind(1)
        same=t.tensor(data0['same'],device='cuda')
    G=t.where(same[:,None],F,G)
    Z=t.where(same[:,None],Q,Z)
    path='mirror'+j+'.npy'
    hashes[path]=verified((path,'mirror_encode'))
    R,U=t.tensor(np.load(path),device='cuda').unbind(1)
    check=pixel_check(j,v,T,F,G,Q,Z,H,P)
    print('pixel',j,check)
    gen=t.Generator(device=T.device).manual_seed(42)
    rotate=t.linalg.qr(t.randn((512,512),device=T.device,dtype=T.dtype,generator=gen)).Q
    names,L,Y,pi=labels(j)
    rows={}
    rank=[]
    pairs0=[]
    rates=[]
    for i in range(0,len(Q),384):
        sl=slice(i,i+384)
        a=post(Q[sl].double(),T)@P.T
        b=post(Z[sl].double(),T)@P.T
        m=post(U[sl].double(),T)@P.T
        test,take=decide(a,b,F[sl],G[sl],H)
        scores=dict(fp=F[sl]@H.T,p376=a,white=b,test=test,mean=(a+b)/2,geom=(a*b).sqrt(),
                    high=t.maximum(a,b),low=t.minimum(a,b),inverse=t.where(take,a,b),
                    qb=decide(a,b,Q[sl],Z[sl],B)[0],rotate=decide(a,b,F[sl],G[sl],H.double()@rotate)[0],
                    mirror=decide(a,m,F[sl],R[sl],H)[0],mirror_mean=(a+m)/2)
        pairs0.append(tied(scores,take,pi,L,Y[sl]))
        rates.append(take.double().mean(1))
        for k,s in scores.items():
            aa,r=measure(s[:,pi],L,Y[sl],k=='test')
            rows.setdefault(k,[]).append(aa)
            if r is not None:rank.append(r)
    d=report(j,names,rows,L,Y,check,hashes)
    d['ties']=grade(list(rows),pairs0,Y.cpu().numpy())
    rate=t.cat(rates)
    d['rate']=dict(mean=float(rate.mean()),all0=int((rate==0).sum()),all1=int((rate==1).sum()))
    print(j,{k:round(v[0],3) for k,v in d['metrics'].items()})
    print(j,d['ties']['all']['n'],d['ties']['all']['accuracy']['test'],d['rate'])
    d['kd']=original(rows['test'],rank,L,Y)
    print('official',j,d['kd'])
    save('fill_choice',j,d)


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    v=load()
    for j in '12':run(j,v)
    print('DONE')
