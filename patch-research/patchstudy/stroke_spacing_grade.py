"""Test the frozen stroke spacing map with a within-box distortion control."""
from stroke_spacing_encode import extract,cv2,load,Interior,visual,paths
from matched_grade import family,Images,variants
from direct_core import init,features,t,np,labels,interval,post,verified,save
from ranking_depth import measure
from direct_verify import replay
from pathlib import Path
import json,time

VIEWS=('raw','four','stretch','reflected','mix','mix_null')
KEYS=tuple(b+'_'+k for b in ('fp','p376') for k in VIEWS)


def score(x,u,H,P,T):
    out={}
    for i,(b,h) in enumerate([('fp',H),('p376',P)]):
        if i==0:
            raw=x[:,0,0]
            four=x[:,:,0].mean(1)
            first,second=u[:,:,:,0].mean(2).unbind(1)
        else:
            def probs(a):return post(a.reshape(-1,512).double(),T).reshape(*a.shape[:-1],-1)
            q=probs(x[:,:,1])
            raw=q[:,0]
            four=q.mean(1)
            first,second=probs(u[:,:,:,1]).mean(2).unbind(1)
        a=raw@h.T
        f=four@h.T
        w=first@h.T
        n=second@h.T
        for tag,s in zip(VIEWS,[a,f,w,n,(f+w)*.5,(f+n)*.5]):out[b+'_'+tag]=s
    return out


def verify(j,model,x,u,H,P,T,n=12):
    _,g,_,s,_=paths('sketchy_'+j)
    def calc(iq,ig):
        ds=Interior([s[k] for k in iq])
        raw,a,_=[t.stack(z).cuda() for z in zip(*(ds[i] for i in range(len(ds))))]
        v=variants(model,raw,a)
        z,_=extract(model,raw,a)
        h,_,b,_=visual(model,t.stack([Images(g)[k] for k in ig]).cuda())
        d=score(v,z,h,post(b.double(),T),T)
        return t.stack([d[k] for k in KEYS],1)
    iq=np.linspace(0,len(x)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    codes=score(x[iq],u[iq],H,P,T)
    ref=t.stack([codes[k] for k in KEYS],1)
    high=ref.argmax(2).flatten().tolist()
    k=len(high)
    solo=t.stack([calc([i],[h])[0,:,0] for i,h in zip(iq,ig)])
    b=calc(iq,ig)
    c=calc(iq[::-1]+iq[:3],high+ig[::-1]+ig)
    d=calc(iq,high+ig)
    e=calc(iq[::-1]+iq,ig)
    errors=[solo-b.diagonal(dim1=0,dim2=2).T,b-ref[:,:,ig],b-c[:n,:,k:k+n].flip([0,2]),
            b-c[:n,:,k+n:].flip(0),b[:3]-c[n:,:,k+n:],b-d[:,:,k:],d-ref[:,:,high+ig],
            b-e[n:],b-e[:n].flip(0)]
    mx=t.stack([z.abs().amax(0) if z.ndim==2 else z.abs().amax((0,2)) for z in errors]).amax(0)
    assert float(mx.max())<2.e-4,mx
    return dict(max_abs=dict(zip(KEYS,mx.tolist())),pairs=n,tol=2e-4,
                higher=(ref.amax(2)>ref[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist())


def freeze(j,v):
    _,H,_,B,T,_,sha=features(j)
    T=T.double()
    P=post(B.double(),T)
    old='matched'+j+'.npy'
    new='stroke_spacing'+j+'.npz'
    sha[old]=verified((old,'matched_encode'))
    sha[new]=verified((new,'stroke_spacing_encode'))
    x=t.as_tensor(np.load(old),device=T.device)
    with np.load(new) as z:
        u=t.as_tensor(z['u'],device=T.device)
        gap=z['count']
    ck=verify(j,v,x,u,H,P,T)
    print(j,'checked',max(ck['max_abs'].values()),flush=True)
    S={k:H.new_empty(len(x),len(H),dtype=t.float32 if k.startswith('fp_') else t.float64)
       for k in KEYS}
    for i in range(0,len(x),192):
        z=slice(i,i+192)
        for k,m in score(x[z],u[z],H,P,T).items():S[k][z]=m
    print(j,'frozen',flush=True)
    return S,sha,ck,gap


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    S,sha,ck,gap=freeze(j,v)
    names,L,Y,pi=labels(j)
    col=int(j)-1
    y=Y.cpu().numpy()
    rows,ranks={},{}
    for k,s in S.items():
        parts=[measure(w[:,pi],L,z,True) for w,z in zip(s.split(384),Y.split(384))]
        rows[k],ranks[k]=[t.cat(a) for a in zip(*parts)]
    del S,s
    maps={k:v[:,[col,col+2,4,5,11]].numpy() for k,v in rows.items()}
    means={k:v.mean(0).tolist() for k,v in maps.items()}
    print(j,'full',{k:round(v[0],4) for k,v in means.items()},flush=True)
    old='ink_scale_'+j+'.json'
    sha[old]=verified((old,'ink_scale'))
    prev=json.loads(Path(old).read_bytes())
    ck['base_max']=max(float(abs(np.subtract(means[k],a)).max()) for k,a in prev['metrics'].items())
    assert ck['base_max']<.001
    hard=np.maximum.reduce([maps[k][:,0] for k in prev['metrics']])<50
    contrasts=[('mix','raw'),('mix','four'),('mix','mix_null'),('stretch','four'),
               ('stretch','reflected'),('mix_null','four')]
    gains={}
    for b in ('fp','p376'):
        m={k:maps[b+'_'+k] for k in VIEWS}
        out={}
        for test,base in contrasts:
            d=m[test]-m[base]
            a=d[:,0]
            out[test+'_minus_'+base]=dict(delta=[interval(x,y) for x in d.T],
              gain=interval(a.clip(0),y),cost=interval((-a).clip(0),y),hard=interval(a[hard],y[hard]),
              lost=int((a<=-5).sum()),won=int((a>=5).sum()))
        ceiling=np.maximum(m['stretch'][:,0],m['four'][:,0])
        out['known_AP_only']=dict(upper=float(ceiling.mean()),over_four=interval(ceiling-m['four'][:,0],y),
                                over_raw=interval(ceiling-m['raw'][:,0],y))
        gains[b]=out
    geom=gap[:,1:]/np.maximum(gap[:,:1],1)
    counts=dict(total=int(gap[:,0].sum()),nonempty=int((gap[:,0]>0).sum()),
                separation=geom.mean(0).tolist(),paired=interval(100*(geom[:,1]-geom[:,2]),y))
    print(j,'gap',counts,flush=True)
    kd=replay(j,rows,ranks,L,Y)
    save('stroke_spacing_grade',j,dict(metrics=means,gains=gains,geometry=counts,check=ck,kd=kd,
        hard=int(hard.sum()),inputs=sha,seconds=time.monotonic()-start,workers=min(9,len(rows)),
        device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    v=load()
    for j in '12':
        while True:
            txt=Path('stroke_spacing_encode.log').read_text()
            if 'stroke_spacing_encode_'+j+'.json' in txt:break
            if 'Traceback' in txt or 'DONE' in txt:raise RuntimeError(txt[-300:])
            time.sleep(5)
        run(j,v)
    print('DONE')
