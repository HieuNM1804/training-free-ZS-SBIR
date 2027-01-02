"""Reflect all patch messages in the FP axis to isolate the odd part of a maximum."""
from fp_reflect_encode import read,tokens,Readouts,load,paths,Images
from fp_cross_check import balanced
from direct_core import t,np,init,save,verified,labels,interval
from direct_verify import replay
from ranking_depth import measure
from pathlib import Path
import json,hashlib,time

KEYS=('fp','both','M','R','even','test')


def view(x,h):
    # Use unrounded values of projection even when the winning index is tied.
    v=x@h.T
    s=v[:,0]
    a=(x[:,1:]*x[:,:1]).sum(2)
    reflected=(2*a[:,:,None])*s[:,None,:]-v[:,1:]
    return s,v.amax(1),t.maximum(s,reflected.amax(1))


def score(x,y,h):
    s,a,b=view(x,h)
    r,c,d=view(y,h)
    whole=(s+r)*.5
    m=(a+c)*.5
    z=(b+d)*.5
    return dict(fp=s,both=whole,M=m,R=z,even=.5*(m+z),test=whole+(m-z))


def verify(j,model,x,y,H,n=12):
    _,g,_,s0,_=paths('sketchy_'+j)
    def calc(iq,ig):
        def get(fs,ids):
            ds=Images([fs[i] for i in ids])
            return t.stack([ds[i] for i in range(len(ds))]).cuda()
        a,b,_=read(model,get(s0,iq))
        h=tokens(model,get(g,ig))[:,0]
        d=score(a,b,h)
        return t.stack([d[k] for k in KEYS],1)
    iq=np.linspace(0,len(x)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    base=score(x[iq],y[iq],H)
    ref=t.stack([base[k] for k in KEYS],1)
    high=t.cat([ref.argmax(2).flatten(),(base['R']-base['both']).argmax(1)]).tolist()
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
    geom=[]
    rv=[]
    for u in [x[iq],y[iq]]:
        v=t.nn.functional.normalize(u.double(),dim=2)
        p,f=v[:,1:],v[:,:1]
        r=2*(p*f).sum(2,keepdim=True)*f-p
        geom.append(max(float((r@r.mT-p@p.mT).abs().max()),float(((r-p)*f).sum(2).abs().max())))
        rv.append((t.cat([f,r],1)@H.T.double()).amax(1))
    err=float(((rv[0]+rv[1])*.5-base['R']).abs().max())
    assert max(geom)<1.e-12 and err<1e-5
    return dict(max_abs=dict(zip(KEYS,mx.tolist())),pairs=n,tol=2e-4,cosine=err,gram=max(geom),
             higher=(ref.amax(2)>ref[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist())


def freeze(j,model):
    files={'ce_tokens'+j+'.npy':'ce_tokens','fp_reflect'+j+'.npy':'fp_reflect_encode',
           'photo'+j+'.npy':'gallery_fp'}
    sha={name:verified((name,log)) for name,log in files.items()}
    x,y,h=[t.as_tensor(np.load(path,mmap_mode='c'),device='cuda') for path in files]
    H=h.T.contiguous()
    ck=verify(j,model,x,y,H)
    print(j,'pixel',max(ck['max_abs'].values()),flush=True)
    mats={k:H.new_empty(len(x),len(H)) for k in KEYS}
    for i in range(0,len(x),64):
        z=slice(i,i+64)
        d=score(x[z],y[z],H)
        for k,a in d.items():mats[k][z]=a
    ck['score_range']=[float(mats['test'].min()),float(mats['test'].max())]
    ck['hash']={k:hashlib.sha256(v.cpu().numpy()).hexdigest() for k,v in mats.items()}
    old='fp_cross_check_'+j+'.json'
    sha[old]=verified((old,'fp_cross_check'))
    prev=json.loads(Path(old).read_bytes())
    assert all(ck['hash'][k]==prev['check']['hash'][w] for k,w in [('fp','fp'),('both','both'),('M','max')])
    print(j,'frozen',flush=True)
    return sha,ck,mats


def diagnostics(scores,L,Y,pi):
    output={}
    for j in range(0,len(Y),128):
        z=slice(j,j+128)
        f=scores['both'][z][:,pi]
        o=f.argsort(dim=1,descending=True,stable=True)
        hit=L[o]==Y[z,None]
        a=(scores['M'][z][:,pi]-f).gather(1,o)
        b=(scores['R'][z][:,pi]-f).gather(1,o)
        assert (a>=0).all() and (b>=0).all()
        for cut,K in [('full',len(L)),('top',200)]:
            p=hit[:,:K-1]
            good=p!=hit[:,1:K]
            groups=[]
            for first in (True,False):
                mask=good&(p==first)
                acc=[mask.sum(1)]
                for w in (a,b,a+b,a-b,(a>0).float()):
                    diff=(w[:,:K-1]-w[:,1:K]).double()*(1 if first else -1)
                    acc.append((mask*(50+50*diff.sign())).sum(1))
                groups.append(t.stack(acc,1))
            output.setdefault(cut,[]).append(t.stack(groups,1).cpu().numpy())
    y=Y.cpu().numpy()
    return {k:balanced(np.concatenate(v),y,['true_gain','reflected_gain','even','odd','bit']) for k,v in output.items()}


@t.inference_mode()
def run(j,model):
    start=time.monotonic()
    sha,ck,mats=freeze(j,model)
    names,L,Y,pi=labels(j)
    y=Y.cpu().numpy()
    col=int(j)-1
    rows,ranks={},{}
    for k,v in mats.items():
        chunks=[measure(q[:,pi],L,yg,True) for q,yg in zip(v.split(384),Y.split(384))]
        rows[k],ranks[k]=[t.cat(z) for z in zip(*chunks)]
    nums={k:a[:,[col,col+2,4,5,11]].numpy() for k,a in rows.items()}
    mean={k:r.mean(0).tolist() for k,r in nums.items()}
    print(j,'full',{k:round(d[0],4) for k,d in mean.items()},flush=True)
    delta={k:[interval(d,y) for d in (nums['test']-v).T] for k,v in nums.items() if k!='test'}
    rel={k:interval(v[:,0]-nums['fp'][:,0],y) for k,v in nums.items() if k!='fp'}
    diag=diagnostics(mats,L,Y,pi)
    print(j,'top',[(k,round(q[0],3)) for k,q in diag['top']['values'].items()],flush=True)
    old='fp_order_bound_'+j+'.json'
    sha[old]=verified((old,'fp_order_bound'))
    ctrl=json.loads(Path(old).read_bytes())['comparisons']
    ck['reverse_bit']=max(abs(diag[z]['values']['bit'][0]+ctrl[z+'_all']['values']['acc'][0]-100) for z in diag)
    assert ck['reverse_bit']<.05
    classes={n:{k:float(v[y==i,0].mean()) for k,v in nums.items()} for i,n in enumerate(names)}
    kd=replay(j,rows,ranks,L,Y)
    save('fp_mirror_max',j,dict(metrics=mean,delta=delta,vs_fp=rel,matched=diag,
         classes=classes,inputs=sha,check=ck,kd=kd,seconds=time.monotonic()-start,
         device=t.cuda.get_device_name(),workers=len(rows),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    model=Readouts(load())
    for j in '12':run(j,model)
    print('DONE')
