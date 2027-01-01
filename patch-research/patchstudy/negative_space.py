"""Score one sketch and one photo, then analyze per-class pairs after ranking."""
from direct_core import features,post,labels,init,save,t,np,verified
from ranking_depth import measure,original
from template_retention import report
from fill_location import sources
from negative_space_encode import load,cv2,paths,Space,render,permutation,Path
from color_completion_encode import Images,encode,data
import time


def replay(j,v,T,Q,P):
    _,g,_,q,_=paths('sketchy_'+j)
    def pixels(qi,gi):
        sketches=Space([q[i] for i in qi])
        args=[t.stack(z).cuda() for z in zip(*(sketches[k] for k in range(len(qi))))]
        u=render(v,*args,permutation())[0][:,0]
        photos=Images([g[i] for i in gi])
        raw=t.stack([photos[k] for k in range(len(gi))]).cuda()
        mu,sd=[t.tensor(w,device=T.device)[:,None,None] for w in (data.CLIP_MEAN,data.CLIP_STD)]
        x=raw.permute(0,3,1,2).contiguous().float()/255
        b=encode(v,(x-mu)/sd)[2]
        return post(u.double(),T)@post(b.double(),T).T
    iq=np.linspace(0,len(q)-1,12,dtype=int).tolist()
    ie=((np.linspace(0,len(g)-1,12,dtype=int)+9)%len(g)).tolist()
    nx=len(iq)
    scores=post(Q[iq].double(),T)@P.T
    high=scores.argmax(1).tolist()
    p=t.stack([pixels([i],[k])[0,0] for i,k in zip(iq,ie)])
    b=pixels(iq,ie)
    c=pixels(iq[::-1]+iq[:3],high+ie[::-1]+ie)
    d=pixels(iq,high+ie)
    e=pixels(iq+iq[::-1],ie)
    z=[p-b.diag(),b-scores[:,ie],b-c[:nx,nx:2*nx].flip([0,1]),
       b-c[:nx,2*nx:].flip(0),b[:3]-c[nx:,2*nx:],b-d[:,nx:],d-scores[:,high+ie],
       b-e[:nx],b-e[nx:].flip(0)]
    err=[float(x.abs().max()) for x in z]
    assert np.all(np.isfinite(err)) and max(err)<2e-4
    return dict(absolute=err,strict_higher=int((scores.max(1).values>scores[:,ie].diag()).sum()),
                pairs=nx,tolerance=2e-4)


def concordance(m,y,d):
    # Global weighted-pair estimate and equally weighted class mean.
    # Larger h on the left. Exclude ties in h and zero-mass queries.
    a=m[:,0]
    h=m[:,1]/a.clip(min=1e-12)
    bins=np.floor(np.log2(a.clip(min=1e-12)))
    u=np.unique(y)
    results=[]
    for c in u:
        idx=np.where((y==c)&(a>0))[0]
        i,k=np.where(h[idx,None]>h[None,idx])
        q,t0=idx[i],idx[k]
        correct=50+50*np.sign(d[q]-d[t0])
        vals=[]
        for mask in (q>=0,bins[q]==bins[t0]):
            vals.append([correct[mask].sum(),int(mask.sum())])
        results.append(vals)
    data0=np.array(results)
    C=len(u)
    w=np.random.default_rng(42).multinomial(C,np.ones(C)/C,10000)
    w=np.vstack([np.ones(C),w])
    def ci(x):return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]
    ret={}
    for s,key in enumerate(('all','equal_bin')):
        right,count=data0[:,s].T
        assert min(count)>0
        ret[key]=dict(n=int(count.sum()),micro=ci((w@right)/(w@count)),macro=ci(w@(right/count)/C),
                      classes=int((right>50*count).sum()))
    return ret


@t.inference_mode()
def run(j,v):
    for _ in range(600):
        log=Path('negative_space_encode.log').read_text()
        if 'negative_space_encode_'+j+'.json ' in log:break
        if 'Traceback' in log:raise RuntimeError(log[-430:])
        time.sleep(2)
    else:raise TimeoutError(j)
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    P=post(B.double(),T)
    path='negative_space'+j+'.npz'
    hashes[path]=verified((path,'negative_space_encode'))
    with np.load(path) as data0:
        z=t.tensor(data0['q'],device=T.device)
        m=data0['mass']
    tags=('test','matched','anti','shuffle','even','half','white')
    assert z.shape==(len(Q),len(tags),512)
    check=replay(j,v,T,z[:,0],P)
    print('pixels',j,check)
    names,L,Y,pi=labels(j)
    rows={}
    rank=[]
    for i in range(0,len(Q),256):
        sl=slice(i,i+256)
        scores=post(z[sl].flatten(0,1).double(),T)@P.T
        scorers=dict(fp=F[sl]@H.T,p376=post(Q[sl].double(),T)@P.T)
        scorers.update(zip(tags,scores.view(-1,len(tags),len(B)).unbind(1)))
        for k,s in scorers.items():
            a,r=measure(s[:,pi],L,Y[sl],k=='test')
            rows.setdefault(k,[]).append(a)
            if r is not None:rank.append(r)
    y=Y.cpu().numpy()
    out={k:t.cat(z).numpy() for k,z in rows.items()}
    d=report(j,names,rows,L,Y,check,hashes)
    # The 'inside' argument is required by earlier post-ranking source code.
    # Alias to the matched intensity control and remove duplicated output.
    ext=dict(out,inside=out['matched'])
    source=sources(j,names,y,ext)
    for block in source['hard'].values():
        for key in ('low','others'):
            del block[key]['metrics']['inside'],block[key]['delta']['inside']
    d['source']=source
    d['concordance']=concordance(m,y,(out['white']-out['p376'])[:,int(j)-1])
    print(j,{k:round(v[0],3) for k,v in d['metrics'].items()})
    print(j,d['concordance'])
    print(j,source['hard']['p376']['low']['metrics'])
    d['kd']=original(rows['test'],rank,L,Y)
    print('official',j,d['kd'])
    save('negative_space',j,d)


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    model=load()
    for j in '12':run(j,model)
    print('DONE')
