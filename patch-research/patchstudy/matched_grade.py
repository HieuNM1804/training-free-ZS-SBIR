"""Compare every intervention only with its own parent. Input views are shared by both families."""
from matched_encode import variants,Interior,cv2,load,paths
from fill_choice_encode import visual
from gallery import Images
from direct_core import features,labels,post,t,np,verified,save,init,interval
from direct_verify import replay
from ranking_depth import measure
from hidden_words import read,store,top
from pathlib import Path
import json,time

VIEWS=('raw','painted','mirror','two','four')


def means(x):
    a,b,c,d=x.unbind(1)
    return dict(raw=a,painted=c,mirror=(a+b)*.5,two=(a+c)*.5,four=(a+b+c+d)*.25)


def family(u,T):
    f=means(u[:,:,0])
    q=means(post(u[:,:,1].reshape(-1,512).double(),T).reshape(len(u),4,-1))
    return f,q


def photo_codes(p):
    ix,w=read(store(p))
    mu=(1-w.sum(1,keepdim=True))/(p.size(1)-ix.size(1))
    fixed=mu.expand_as(p).contiguous().scatter_(1,ix,w)
    add=(p-mu).scatter_(1,ix,0.)
    return fixed,add


def score(u,H,P,T,codes):
    f,q=family(u,T)
    d={'fp_'+k:v@H.T for k,v in f.items()}
    for k,v in q.items():d['p376_'+k]=v@P.T
    w=q['four']
    d['p376_even']=w@codes[0].T
    d['p376_cross']=d['p376_even']+top(w)@codes[1].T
    return d


def verify(j,v,u,H,P,T,codes,n=12):
    _,g,_,s,_=paths('sketchy_'+j)
    def calc(iq,ig):
        ds=Interior([s[k] for k in iq])
        raw,a,_=[t.stack(z).cuda() for z in zip(*(ds[i] for i in range(len(ds))))]
        x=variants(v,raw,a)
        h,_,b,_=visual(v,t.stack([Images(g)[i] for i in ig]).cuda())
        p=post(b.double(),T)
        return t.stack(list(score(x,h,p,T,photo_codes(p)).values()),1)
    iq=np.linspace(0,len(s)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    d=score(u[iq],H,P,T,codes)
    ref=t.stack(list(d.values()),1)
    best=ref.argmax(2).flatten().tolist()
    count=len(best)
    a=t.stack([calc([i],[k])[0,:,0] for i,k in zip(iq,ig)])
    b=calc(iq,ig)
    c=calc(iq[::-1]+iq[:4],best+ig[::-1]+ig)
    g1=calc(iq,best+ig)
    e=calc(iq[::-1]+iq,ig)
    errors=[a-b.diagonal(dim1=0,dim2=2).T,b-ref[:,:,ig],b-c[:n,:,count:count+n].flip([0,2]),
            b-c[:n,:,count+n:].flip(0),b[:4]-c[n:,:,count+n:],b-g1[:,:,count:],g1-ref[:,:,best+ig],
            b-e[n:],b-e[:n].flip(0)]
    mx=t.stack([q.abs().amax(0) if q.ndim==2 else q.abs().amax((0,2)) for q in errors]).amax(0)
    assert float(mx.max())<2.e-4
    return dict(max_abs=dict(zip(d,mx.tolist())),strict_higher=(ref.amax(2)>ref[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist(),
         pairs=n,tol=2e-4)


def summarize(j,rows,Y,names):
    y=Y.cpu().numpy()
    col=int(j)-1
    x={k:r[:,[col,col+2,4,5,11]].numpy() for k,r in rows.items()}
    metrics={k:z.mean(0).tolist() for k,z in x.items()}
    families={}
    def diff(a,b):
        d=a-b
        g=d[:,0]
        return dict(delta=[interval(v,y) for v in d.T],wins=int((np.bincount(y,weights=g)>0).sum()),
                    gain=interval(g.clip(0),y),cost=interval((-g).clip(0),y),
                    above5=int((g>=5).sum()),below5=int((g<=-5).sum()),
                    recovered=int(((a[:,2]==0)&(b[:,2]>0)).sum()),
                    new_blank=int(((b[:,2]==0)&(a[:,2]>0)).sum()))
    for tag in ('fp','p376'):
        f={k[len(tag)+1:]:w for k,w in x.items() if k.startswith(tag+'_')}
        raw=f['raw']
        base={k:diff(z,raw) for k,z in f.items() if k!='raw'}
        four=f['four']
        extra=dict(four_two=diff(four,f['two']),four_mirror=diff(four,f['mirror']))
        if tag=='p376':
            extra.update(cross_four=diff(f['cross'],four),cross_even=diff(f['cross'],f['even']))
        paint=(f['two']-raw+four-f['mirror'])*.5
        flip=(f['mirror']-raw+four-f['two'])*.5
        assert np.max(abs(paint+flip-four+raw))<1.e-8
        item=dict(fill=paint,flip=flip,interaction=four+raw-f['two']-f['mirror'])
        factorial={k:[interval(a,y) for a in z.T] for k,z in item.items()}
        family={n:{k:float(z[y==i,0].mean()) for k,z in f.items()} for i,n in enumerate(names)}
        families[tag]=dict(parent=tag+'_raw',vs_raw=base,paired=extra,factorial=factorial,classes=family)
    return metrics,families


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    F,H,Q,B,T,V,sha=features(j)
    T=T.double()
    P=post(B.double(),T)
    fn='matched'+j+'.npy'
    sha[fn]=verified((fn,'matched_encode'))
    u=t.tensor(np.load(fn),device=T.device)
    codes=photo_codes(P)
    ck=verify(j,v,u,H,P,T,codes)
    print(j,'pixel',max(ck['max_abs'].values()))
    names,L,Y,pi=labels(j)
    rows,ranks={},{}
    for i in range(0,len(u),384):
        sl=slice(i,i+384)
        for k,s in score(u[sl],H,P,T,codes).items():
            a,r=measure(s[:,pi],L,Y[sl],True)
            if k not in ranks:ranks[k]=t.empty(len(Y),len(L),dtype=t.float32)
            rows.setdefault(k,[]).append(a)
            ranks[k][sl]=r
    rows={k:t.cat(v) for k,v in rows.items()}
    metrics,groups=summarize(j,rows,Y,names)
    old_file='hidden_grade_'+j+'.json'
    sha[old_file]=verified((old_file,'hidden_grade'))
    prev=json.loads(Path(old_file).read_bytes())['metrics']
    delta={k:np.subtract(metrics[k],prev[z][:5]).tolist() for k,z in
           [('fp_raw','fp'),('p376_raw','p376'),('p376_four','full'),('p376_cross','true'),('p376_even','flat')]}
    print(j,'scores',{k:round(a[0],4) for k,a in metrics.items()})
    print(j,'replay gap',delta)
    print(j,'within family',[groups[k]['vs_raw']['four']['delta'][0] for k in ('fp','p376')])
    kd=replay(j,rows,ranks,L,Y)
    save('matched_grade',j,dict(metrics=metrics,groups=groups,previous=delta,check=ck,kd=kd,inputs=sha,
        seconds=time.monotonic()-start,workers=9,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    v=load()
    for j in '12':
        while True:
            log=Path('matched_encode.log').read_text()
            if 'matched_encode_'+j+'.json' in log:break
            if 'Traceback' in log or 'DONE' in log:raise RuntimeError(log[-256:])
            time.sleep(3)
        run(j,v)
    print('DONE')
