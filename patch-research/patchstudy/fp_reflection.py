"""Transfer AP optima only in evaluation. Never use transfer outputs to choose a token at inference."""
from fp_reflect_encode import read,tokens,Readouts,load,paths,Images
from direct_core import t,np,init,save,verified,labels,interval
from direct_verify import replay
from ranking_depth import measure,metrics
from pathlib import Path
import json,hashlib,time

KEYS=('fp','flip','both','near','direct','fixed','test')


def flip_index(device):
    return t.arange(49,device=device).view(7,7).flip(1).reshape(-1)


def direction(x):
    f=x[:,0]
    p=x[:,1:]
    a=(p*f[:,None]).sum(-1)
    d=p-a[:,:,None]*f[:,None]
    assert (d.norm(dim=-1)>1.e-6).all()
    return p,a,t.nn.functional.normalize(d,dim=2)


def choose(x,y):
    # No photo, label or other sketch is available.
    a,s,r=direction(x)
    b,z,u=direction(y)
    m=flip_index(x.device)
    criteria=dict(near=(s+z[:,m])*.5,direct=(a*b[:,m]).sum(-1),
                  fixed=(r*u).sum(-1),test=(r*u[:,m]).sum(-1))
    picks={}
    codes={'fp':x[:,0],'flip':y[:,0],'both':(x[:,0]+y[:,0])*.5}
    row=t.arange(len(x),device=x.device)
    for k,score in criteria.items():
        i=score.argmax(1)
        j=i if k=='fixed' else m[i]
        codes[k]=(a[row,i]+b[row,j])*.5
        picks[k]=t.stack([i,j],1)
    return codes,picks,s,z


def verify(j,model,x,y,H,n=12):
    _,g,_,s,_=paths('sketchy_'+j)
    def calc(iq,ig):
        def get(fs,ids):
            ds=Images([fs[i] for i in ids])
            return t.stack([ds[i] for i in range(len(ds))]).cuda()
        a,b,_=read(model,get(s,iq))
        h=tokens(model,get(g,ig))[:,0]
        codes,p,_,_=choose(a,b)
        return t.stack([codes[k]@h.T for k in KEYS],1),t.stack(list(p.values()),1)
    iq=np.linspace(0,len(x)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    codes,p,_,_=choose(x[iq],y[iq])
    ref=t.stack([codes[k]@H.T for k in KEYS],1)
    high=ref.argmax(2).flatten().tolist()
    k=len(high)
    solo=[calc([i],[h]) for i,h in zip(iq,ig)]
    a=t.stack([e[0][0,:,0] for e in solo])
    b,sel=calc(iq,ig)
    c,sc=calc(iq[::-1]+iq[:3],high+ig[::-1]+ig)
    d,sd=calc(iq,high+ig)
    e,se=calc(iq[::-1]+iq,ig)
    assert t.equal(sel,t.cat([z[1] for z in solo])) and t.equal(sel,t.stack(list(p.values()),1))
    assert t.equal(sc[:n].flip(0),sel) and t.equal(sel,se[n:]) and t.equal(sd,sel)
    errors=[a-b.diagonal(dim1=0,dim2=2).T,b-ref[:,:,ig],b-c[:n,:,k:k+n].flip([0,2]),
            b-c[:n,:,k+n:].flip(0),b[:3]-c[n:,:,k+n:],b-d[:,:,k:],d-ref[:,:,high+ig],
            b-e[n:],b-e[:n].flip(0)]
    mx=t.stack([z.abs().amax(0) if z.ndim==2 else z.abs().amax((0,2)) for z in errors]).amax(0)
    assert float(mx.max())<2.e-4
    return dict(max_abs=dict(zip(KEYS,mx.tolist())),pairs=n,identical_choices=True,tol=2e-4,
             higher=(ref.amax(2)>ref[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist())


def freeze(j,model):
    files={'ce_tokens'+j+'.npy':'ce_tokens','fp_reflect'+j+'.npy':'fp_reflect_encode',
           'fp_ink'+j+'.npy':'fp_reflect_encode','photo'+j+'.npy':'gallery_fp'}
    sha={name:verified((name,log)) for name,log in files.items()}
    x,y,ink,h=[t.as_tensor(np.load(path,mmap_mode='c'),device='cuda') for path in files]
    H=h.T.contiguous()
    ck=verify(j,model,x,y,H)
    print(j,'pixel',ck,flush=True)
    rows=[]
    for sl in ((a,a+384) for a in range(0,len(x),384)):
        i,e=sl
        codes,picks,s,z=choose(x[i:e],y[i:e])
        rows.append((codes,picks,s,z))
    join=lambda i,k:t.cat([r[i][k] for r in rows])
    codes={k:join(0,k) for k in KEYS}
    picks={k:join(1,k) for k in rows[0][1]}
    s,z=[t.cat([r[i] for r in rows]) for i in (2,3)]
    idx=s.argsort(dim=1,descending=True,stable=True)
    idx2=z.argsort(dim=1,descending=True,stable=True)
    ck['chosen_hash']={k:hashlib.sha256(v.cpu().numpy()).hexdigest() for k,v in picks.items()}
    ck['rank_map']=hashlib.sha256(t.stack([idx,idx2],1).cpu().numpy()).hexdigest()
    print(j,'locked',flush=True)
    return x,y,ink,H,sha,ck,codes,picks,s,z,idx,idx2


def patch_ap(j,x,H,L,Y,pi):
    # All 49 full-gallery rankings. Use the same seed-42 tie order in every row.
    col=int(j)-1
    limit=200 if col else len(H)
    G=H[pi].T.contiguous()
    rank=t.arange(1,limit+1,device=G.device,dtype=t.float64)
    aps=[]
    checks=[]
    sample=t.linspace(0,len(x)-1,16,device=G.device).long()
    for i in range(0,len(x),48):
        a=x[i:i+48,1:].reshape(-1,512)
        y=Y[i:i+48].repeat_interleave(49)
        scores=a@G
        ix=scores.argsort(dim=1,descending=True,stable=True)
        h=L[ix[:,:limit]]==y[:,None]
        c=h.cumsum(1,dtype=t.int32)
        ap=((h*c)/rank).sum(1)*100/c[:,-1].clamp_min(1)
        aps.append(ap.view(-1,49))
        chosen=sample[(sample>=i)&(sample<i+48)]-i
        if len(chosen):
            row=(49*chosen[:,None]+t.arange(49,device=G.device)).flatten()
            p=100 if not col else 200
            prec=h[row,:p].double().mean(1)*100
            o=ix[row]
            r=t.empty_like(o,dtype=t.float32).scatter_(1,o,t.arange(1,len(H)+1,device=G.device,dtype=t.float32).expand_as(o))
            checks.append(((1.-r/(len(H)+1)).cpu(),y[row].cpu(),t.stack([ap[row],prec],1).cpu()))
        del ix,h,c,scores
        if (i+48)%4800==0:print(j,'patches',i+48,flush=True)
    rs,ys,ref=[t.cat(a) for a in zip(*checks)]
    kd=100*t.cat(list(metrics.metric_batches(zip(rs,ys),L.cpu(),200 if col else 0,200 if col else 100,6))).double()
    err=float((kd-ref).abs().max())
    assert err<.001
    return t.cat(aps),dict(n=len(kd),max_abs=err)


def ratio_interval(v,w,y):
    # One weight per class, paired across both directions, for unequal denominators.
    _,ix=np.unique(y,return_inverse=True)
    k=ix.max()+1
    weights=np.random.default_rng(42).multinomial(k,np.ones(k)/k,10000)
    a=np.bincount(ix,weights=v)
    b=np.bincount(ix,weights=w)
    z=weights@b
    assert z.min()>0
    return [float(a.sum()/b.sum()),*np.quantile((weights@a)/z,[.025,.975]).tolist()]


def pair_audit(ap,ink,angle,order,pos,labels):
    # First dimension = target view, source AP is only a diagnostic surrogate.
    n=len(labels)
    src=ap[::-1]
    mapped={'content':src[:,:,pos],'screen':src,
            'rank':np.take_along_axis(src,np.take_along_axis(order[::-1],order.argsort(2),2),2)}
    out={}
    _,ix=np.unique(labels,return_inverse=True)
    k=ix.max()+1
    wm=np.random.default_rng(42).multinomial(k,np.ones(k)/k,10000)
    weights=np.vstack([np.ones(k),wm])
    def fetch(a,ind):return np.take_along_axis(a,ind,2)
    for name,pair in [('adjacent',np.array([np.arange(11),np.arange(1,12)])),
                      ('all',np.triu_indices(12,1))]:
        i=order[:,:,pair[0]]
        h=order[:,:,pair[1]]
        good=fetch(ink,i)==fetch(ink,h)
        mask=good & (fetch(angle,i)-fetch(angle,h)<=.01)
        d=np.sign(fetch(ap,i)-fetch(ap,h))
        rates={}
        count={}
        for key,z in mapped.items():
            s=np.sign(fetch(z,i)-fetch(z,h))
            a=[]
            nums=[]
            for sign in (1,-1):
                w=mask*((s==sign)+.5*(s==0))
                nc=np.bincount(ix,weights=w.sum((0,2)))
                vc=np.bincount(ix,weights=((50+50*sign*d)*w).sum((0,2)))
                assert (weights@nc).min()>0
                a.append((weights@vc)/(weights@nc))
                nums.append(float(w.sum()))
            rates[key]=.5*(a[0]+a[1])
            count[key]=nums
        for k0 in ('screen','rank'):rates['content_minus_'+k0]=rates['content']-rates[k0]
        out[name]=dict(pairs=int(mask.sum()),sketches=int(mask.any((0,2)).sum()),count=count,
            balanced={z:[float(v[0]),*np.quantile(v[1:],[.025,.975]).tolist()] for z,v in rates.items()})
    return out


def transfers(a,b,ink,s,z,idx,idx2,F,G,y):
    n=len(y)
    pos=flip_index(a.device).cpu().numpy()
    ap=t.stack([a,b]).cpu().numpy()
    order=t.stack([idx,idx2]).cpu().numpy()
    angle=t.stack([s,z]).cpu().numpy()
    ink=np.stack([ink.cpu().numpy(),ink.cpu().numpy()[:,pos]])
    base=np.stack([F,G])
    chosen=ap.argmax(2)
    top=ap.max(2)
    source=chosen[::-1]
    rank=np.take_along_axis(order[::-1].argsort(2),source[:,:,None],2)
    place={'content':pos[source],'screen':source,'rank':np.take_along_axis(order,rank,2).squeeze(2)}
    data={}
    ref=base.mean(0)
    def desc(v):return interval(v.mean(0),y)
    def take(x,ind):return np.take_along_axis(x,ind[:,:,None],2).squeeze(2)
    gains={}
    switch=top[::-1]>base[::-1]
    cnt=(ap==top[:,:,None]).sum(2)
    for k,m in place.items():
        pred=take(ap,m)
        better=(ap>pred[:,:,None]).sum(2)
        partial=np.where(switch,pred,base)
        gains[k]=pred
        data[k]=dict(ap=desc(pred),top1=desc(100.*(better==0)),top3=desc(100.*(better<3)),
               switch_ap=desc(partial),switch_gain=desc(partial-base),gain=desc(pred-base),
               by_dir=pred.mean(1).tolist(),win10=desc(100.*(pred>=base+10)),
               lose10=desc(100.*(pred<=base-10)))
    contrast={}
    for k in ('screen','rank'):
        mask=place['content']!=place[k]
        d=gains['content']-gains[k]
        contrast[k]=dict(diff=desc(d),change=int(mask.sum()),
             conditional=ratio_interval((d*mask).sum(0),mask.sum(0),y),
             no_ties=ratio_interval((d*(cnt[::-1]==1)).sum(0),(cnt[::-1]==1).sum(0),y))
    checks=pair_audit(ap,ink,angle,order,pos,y)
    return dict(mean_fp=float(ref.mean()),best=desc(top),fp_or_best=desc(np.maximum(top,base)),
         dir_best=top.mean(1).tolist(),dir_plus=np.maximum(top,base).mean(1).tolist(),
         tied=(cnt>1).sum(1).tolist(),switch=desc(switch*100.),transfer=data,contrast=contrast,pairs=checks)


@t.inference_mode()
def run(j,model):
    start=time.monotonic()
    x,y,ink,H,sha,ck,codes,picks,s,z,idx,idx2=freeze(j,model)
    names,L,Y,pi=labels(j)
    col=int(j)-1
    label=Y.cpu().numpy()
    rows,ranks={},{}
    for k,v in codes.items():
        chunks=[measure((q@H.T)[:,pi],L,yg,True) for q,yg in zip(v.split(384),Y.split(384))]
        rows[k],ranks[k]=[t.cat(z) for z in zip(*chunks)]
    nums={k:a[:,[col,col+2,4,5,11]].numpy() for k,a in rows.items()}
    mean={k:r.mean(0).tolist() for k,r in nums.items()}
    print(j,'full mAP',{k:round(d[0],4) for k,d in mean.items()},flush=True)
    src='matched_grade_'+j+'.json'
    sha[src]=verified((src,'matched_grade'))
    old=json.loads(Path(src).read_bytes())['metrics']
    ck['matched']=max(float(abs(np.subtract(mean[k],old[p])[:3]).max()) for k,p in
                      [('fp','fp_raw'),('both','fp_mirror')])
    assert ck['matched']<.001
    delta={k:[interval(d,label) for d in (nums['test']-v).T] for k,v in nums.items() if k!='test'}
    rel={k:interval(v[:,0]-nums['fp'][:,0],label) for k,v in nums.items() if k!='fp'}
    a,ck['kd_patch_raw']=patch_ap(j,x,H,L,Y,pi)
    b,ck['kd_patch_flip']=patch_ap(j,y,H,L,Y,pi)
    info=transfers(a,b,ink,s,z,idx,idx2,nums['fp'][:,0],nums['flip'][:,0],label)
    print(j,'transfer',[(k,w['ap'][0],w['switch_gain'][0]) for k,w in info['transfer'].items()])
    print(j,'balanced',info['pairs']['adjacent']['balanced'],flush=True)
    mask=t.arange(len(Y),device=x.device)
    selection={}
    for k,(i,h) in ((k,u.T) for k,u in picks.items()):
        selection[k]=dict(ink=float(ink[mask,i].float().mean()),same_near=float((i==picks['near'][:,0]).float().mean()),
            cosine=float(.5*(s[mask,i]+z[mask,h]).mean()),
            top3=float(((a>a[mask,i,None]).sum(1)<3).float().mean()),
            by_dir=[float(a[mask,i].mean()),float(b[mask,h].mean())])
    classes={n:{k:float(v[label==i,0].mean()) for k,v in nums.items()} for i,n in enumerate(names)}
    kd=replay(j,rows,ranks,L,Y)
    save('fp_reflection',j,dict(metrics=mean,delta=delta,vs_fp=rel,diagnostics=info,selection=selection,
         classes=classes,inputs=sha,check=ck,kd=kd,seconds=time.monotonic()-start,workers=len(rows),
         device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    model=Readouts(load())
    for j in '12':run(j,model)
    print('DONE')
