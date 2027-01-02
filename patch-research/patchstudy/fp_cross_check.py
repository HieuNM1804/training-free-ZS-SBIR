"""One photo, two orientations, no other input. All AP analyses are in evaluation only."""
from fp_reflection import flip_index,patch_ap
from fp_reflect_encode import read,tokens,Readouts,load,paths,Images
from direct_core import t,np,init,save,verified,labels,interval
from direct_verify import replay
from ranking_depth import measure
from pathlib import Path
import json,hashlib,time

KEYS=('fp','both','max','joint','screen','rank','shuffle','max49','cross49','test')


def maps(x,y):
    # y is already aligned to the grid of x. Token zero is kept fixed.
    m=flip_index(x.device)
    screen=t.cat([m.new_zeros(1),m+1])[None].expand(len(x),-1)
    def sort(v):
        sim=(v[:,1:]*v[:,:1]).sum(2)
        return sim.argsort(dim=1,descending=True,stable=True)
    a,b=sort(x),sort(y)
    def pair(r,s):
        out=s.gather(1,r.argsort(dim=1))+1
        return t.nn.functional.pad(out,(1,0))
    return screen,pair(a,b),pair(b,a)


def score(x,y,H):
    m=flip_index(x.device)
    y=t.cat([y[:,:1],y[:,m+1]],1)
    screen,ab,ba=maps(x,y)
    s=x@H.T
    r=y@H.T
    def peak(a,b):
        i=a.argmax(1,keepdim=True)
        return i.squeeze(1),a.gather(1,i).squeeze(1),b.gather(1,i).squeeze(1)
    i,u,check=peak(s,r)
    h,v,other=peak(r,s)
    def val(a,index):return a.gather(1,index[:,None]).squeeze(1)
    def move(a,b):
        return .5*(val(r,a.gather(1,i))+val(s,b.gather(1,h)))
    def rand(q,k):return t.where(k==0,q[:,0],q[:,1:].mean(1))
    _,u49,c49=peak(s[:,1:],r[:,1:])
    _,v49,d49=peak(r[:,1:],s[:,1:])
    d=dict(fp=s[:,0],both=.5*(s[:,0]+r[:,0]),max=.5*(u+v),
           joint=(.5*(s+r)).amax(1),screen=move(screen,screen),rank=move(ab,ba),
           shuffle=.5*(rand(r,i)+rand(s,h)),max49=.5*(u49+v49),
           cross49=.5*(c49+d49),test=.5*(check+other))
    assert ((d['max']>=d['joint']) & (d['joint']>=d['test'])).all()
    return d,(i!=h).byte()+2*(i==0).byte()+4*(h==0).byte()


def verify(j,model,x,y,H,n=12):
    _,g,_,s,_=paths('sketchy_'+j)
    def calc(iq,ig):
        def get(fs,ids):
            ds=Images([fs[i] for i in ids])
            return t.stack([ds[i] for i in range(len(ds))]).cuda()
        a,b,_=read(model,get(s,iq))
        h=tokens(model,get(g,ig))[:,0]
        d,_=score(a,b,h)
        return t.stack([d[k] for k in KEYS],1)
    iq=np.linspace(0,len(x)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    base,_=score(x[iq],y[iq],H)
    ref=t.stack([base[k] for k in KEYS],1)
    high=t.cat([ref.argmax(2).flatten(),(base['max']-base['test']).argmax(1)]).tolist()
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
    # Independent, explicit maximum and cross-score calculation on the small gallery.
    a=x[iq].cpu().numpy()
    w=y[iq].cpu().numpy()
    w=np.concatenate([w[:,:1],w[:,1:].reshape(n,7,7,-1)[:,:,::-1].reshape(n,49,-1)],axis=1)
    h=H[ig].cpu().numpy()
    left=a@h.T
    right=w@h.T
    cross=.5*(np.take_along_axis(left,right.argmax(1)[:,None],1)+
              np.take_along_axis(right,left.argmax(1)[:,None],1))[:,0]
    err=float(abs(cross-base['test'][:,ig].cpu().numpy()).max())
    assert err<2.e-4
    return dict(max_abs=dict(zip(KEYS,mx.tolist())),pairs=n,tol=2e-4,cpu=err,
             higher=(ref.amax(2)>ref[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist())


def freeze(j,model):
    files={'ce_tokens'+j+'.npy':'ce_tokens','fp_reflect'+j+'.npy':'fp_reflect_encode',
           'fp_ink'+j+'.npy':'fp_reflect_encode','photo'+j+'.npy':'gallery_fp'}
    sha={name:verified((name,log)) for name,log in files.items()}
    x,y,ink,h=[t.as_tensor(np.load(path,mmap_mode='c'),device='cuda') for path in files]
    H=h.T.contiguous()
    ck=verify(j,model,x,y,H)
    print(j,'pixel',ck,flush=True)
    mats={k:H.new_empty(len(x),len(H)) for k in KEYS}
    code=t.empty(len(x),len(H),device=H.device,dtype=t.uint8)
    for i in range(0,len(x),64):
        z=slice(i,i+64)
        d,code[z]=score(x[z],y[z],H)
        for k,a in d.items():mats[k][z]=a
    ck['hash']={k:hashlib.sha256(v.cpu().numpy()).hexdigest() for k,v in mats.items()}
    print(j,'locked',flush=True)
    return x,y,ink,H,sha,ck,mats,code


def balanced(v,labels,columns):
    # Per-class bootstrap, equal weight to positive-first and negative-first pairs.
    # v = [N, 2, 1+K], counts followed by sums of quantities of interest.
    k=labels.max()+1
    boot=np.random.default_rng(42).multinomial(k,np.ones(k)/k,10000)
    boot=np.vstack([np.ones(k),boot])
    tab=np.zeros((k,)+v.shape[1:],float)
    np.add.at(tab,labels,v)
    total=(boot@tab.reshape(k,-1)).reshape(-1,*v.shape[1:])
    assert (total[:,:,0]>0).all()
    val=total[:,:,1:]/total[:,:,:1]
    avg=val.mean(1)
    quant=np.quantile(avg[1:],[.025,.975],axis=0)
    return dict(pairs=total[0,:,0].tolist(),queries=int((v[:,:,0].sum(1)>0).sum()),
                directions=val[0].tolist(),values={c:[avg[0,i],*quant[:,i].tolist()] for i,c in enumerate(columns)})


def drops(mats,code,pi,Y,L):
    sample={}
    tally={}
    for i in range(0,len(Y),192):
        z=slice(i,i+192)
        m=mats['max'][z][:,pi]
        x=mats['test'][z][:,pi]
        h=(Y[z,None]==L[None])
        c=code[z][:,pi]
        changed=(c&1)!=0
        d=(m-x).double()
        for name,mask in [('hit',h),('miss',~h)]:
            n=mask.sum(1)
            for lab,r in dict(drop=d,changed=changed*100.,fp_twice=(c==6)*100.).items():
                tally.setdefault(name+'_'+lab,[]).append(((r*mask).sum(1,dtype=t.float64)/n).cpu().numpy())
        o=m.argsort(dim=1,descending=True,stable=True)
        mask=h.gather(1,o)
        m=m.gather(1,o)
        w=changed.gather(1,o)
        d=d.gather(1,o)
        adj=mask[:,:-1]!=mask[:,1:]
        gap=(m[:,:-1]-m[:,1:]).double()
        pos=mask[:,:-1]
        diff=(d[:,1:]-d[:,:-1])*t.where(pos,1.,-1.)
        for key,ok in [('all',adj),('changed',adj&w[:,:-1]&w[:,1:])]:
            both=[]
            for group in (ok&pos,ok&~pos):
                v=[group.sum(1),(group*(50+50*diff.sign())).sum(1),
                   (group*gap).sum(1),(group*diff).sum(1)]
                both.append(t.stack(v,1))
            sample.setdefault(key,[]).append(t.stack(both,1).cpu().numpy())
    y=Y.cpu().numpy()
    pair={k:balanced(np.concatenate(val),y,['miss_loses_more','mean_gap','mean_extra_drop']) for k,val in sample.items()}
    raw={k:np.concatenate(z) for k,z in tally.items()}
    for k in ('drop','changed','fp_twice'):raw['miss_minus_hit_'+k]=raw['miss_'+k]-raw['hit_'+k]
    return dict(adjacent=pair,marginal={k:interval(z,y) for k,z in raw.items()})


def compare(j,x,y,ink,H,L,Y,pi,ap,rev):
    # Only this audit needs to know which photo the sketch was drawn from.
    names,g,_,s,_=paths('sketchy_'+j)
    lookup={(f.parent.name,f.stem):i for i,f in enumerate(g)}
    ids=[lookup[(f.parent.name,f.stem.rsplit('-',1)[0])] for f in s]
    own=pi.argsort()[t.tensor(ids,device=H.device)]
    assert t.equal(L[own],Y)
    m=flip_index(x.device)
    table=H[pi].T.contiguous()
    sums=[]
    for a,b,mask,ans,revans in [(x,y,ink,ap,rev),(y,x,ink[:,m],rev,ap)]:
        result=[]
        for i in range(0,len(a),128):
            z=slice(i,i+128)
            u=a[z,1:]
            c=(u*a[z,:1]).sum(2)
            top=c.argsort(dim=1,descending=True,stable=True)[:,:12]
            l,h=top[:,:-1],top[:,1:]
            def diff(v):return v.gather(1,l)-v.gather(1,h)
            match=(diff(c)<=.01)&(mask[z].gather(1,l)==mask[z].gather(1,h))
            choice=diff(ans[z]).sign()
            teacher=diff(revans[z][:,m]).sign()
            v=b[z,1:][:,m]
            pos=t.arange(len(v),device=v.device)[:,None]
            margin=(v[pos,l]-v[pos,h])@table
            signs=margin.sign()
            truth=(Y[z,None]==L[None])
            owncol=own[z]
            src=signs[t.arange(len(u)),:,owncol].double()
            right=(signs*truth[:,None,:]).sum(2,dtype=t.float64)
            n=truth.sum(1,keepdim=True)
            correct=(right-src)/(n-1)
            wrong=(signs.sum(2,dtype=t.float64)-right)/(len(H)-n)
            col=[]
            for k in [1.,-1.]:
                weight=match*((choice==k).double()+.5*(choice==0).double())
                fields=[weight.sum(1)]
                for sign in (src,correct,wrong,teacher):
                    fields.append(((50+50*k*sign)*weight).sum(1))
                fields.append((50*k*(correct-wrong)*weight).sum(1))
                col.append(t.stack(fields,1))
            result.append(t.stack(col,1).cpu().numpy())
        sums.append(np.concatenate(result))
    return balanced(sums[0]+sums[1],Y.cpu().numpy(),['source','same_other','wrong','other_AP','same_minus_wrong'])


@t.inference_mode()
def run(j,model):
    start=time.monotonic()
    x,y,ink,H,sha,ck,mats,code=freeze(j,model)
    names,L,Y,pi=labels(j)
    col=int(j)-1
    labels_np=Y.cpu().numpy()
    rows,ranks={},{}
    for k,v in mats.items():
        chunks=[measure(q[:,pi],L,yg,True) for q,yg in zip(v.split(384),Y.split(384))]
        rows[k],ranks[k]=[t.cat(z) for z in zip(*chunks)]
    nums={k:a[:,[col,col+2,4,5,11]].numpy() for k,a in rows.items()}
    mean={k:r.mean(0).tolist() for k,r in nums.items()}
    print(j,'scores',{k:round(d[0],4) for k,d in mean.items()},flush=True)
    old='fp_reflection_'+j+'.json'
    sha[old]=verified((old,'fp_reflection'))
    prev=json.loads(Path(old).read_bytes())
    ck['baseline']=max(float(abs(np.subtract(mean[k],prev['metrics'][k])[:3]).max()) for k in ('fp','both'))
    assert ck['baseline']<.001
    delta={k:[interval(d,labels_np) for d in (nums['test']-v).T] for k,v in nums.items() if k!='test'}
    rel={k:interval(v[:,0]-nums['fp'][:,0],labels_np) for k,v in nums.items() if k!='fp'}
    gain={k:interval(v[:,0]-nums['both'][:,0],labels_np) for k,v in nums.items() if k!='both'}
    loss=drops(mats,code,pi,Y,L)
    del mats,code
    print(j,'adjacent',loss['adjacent']['all']['values'],flush=True)
    a,ck['kd_raw']=patch_ap(j,x,H,L,Y,pi)
    b,ck['kd_reverse']=patch_ap(j,y,H,L,Y,pi)
    pairs=compare(j,x,y,ink,H,L,Y,pi,a,b)
    before=prev['diagnostics']['pairs']['adjacent']['pairs']
    assert abs(sum(pairs['pairs'])-before)<1e-6
    print(j,'paired',pairs['values'],flush=True)
    classes={n:{k:float(v[labels_np==i,0].mean()) for k,v in nums.items()} for i,n in enumerate(names)}
    kd=replay(j,rows,ranks,L,Y)
    save('fp_cross_check',j,dict(metrics=mean,delta=delta,vs_fp=rel,vs_both=gain,pairs=pairs,drops=loss,
         classes=classes,inputs=sha,check=ck,kd=kd,seconds=time.monotonic()-start,
         device=t.cuda.get_device_name(),workers=9,peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    model=Readouts(load())
    for j in '12':run(j,model)
    print('DONE')
