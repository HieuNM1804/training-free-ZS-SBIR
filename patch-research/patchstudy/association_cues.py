"""Distinct verbal responses for missing sketch terms. All real scores precede evaluation."""
import hashlib,time,json
from pathlib import Path
from matched_grade import variants,Interior,cv2,load,paths,visual,Images,family
from name_exchange import prefix,classify,swap,slices
from direct_core import t,np,init,save,features,verified,labels,interval,post
from direct_verify import replay
from ranking_depth import measure
from error_triad import tags

SHA='ca74e1ee8334da4cedbdf4f0e567204a03c588a78d1b1e239e4bd14737f6f516'
KEYS=('raw','four','one','matched','shuffled','all','test')


class Cues:
    def __init__(self,N,device):
        src=Path(__file__).with_name('usf_counts.bin').read_bytes()
        assert hashlib.sha256(src).hexdigest()==SHA
        i,j,w,n=np.frombuffer(src,dtype='<u2').reshape(-1,4).astype('int64').T
        assert np.all((w>=2)&(n>=w)) and i.max()<N and j.max()<N and (i!=j).all()
        assert len(np.unique(i*N+j))==len(i)
        a,r=np.unique(i,return_inverse=True)
        b,c=np.unique(j,return_inverse=True)
        self.out=t.as_tensor(b,device=device)
        link=np.zeros(N,dtype='int64')
        link[a]=1+np.arange(len(a))
        perm=np.random.default_rng(42).permutation(len(a))
        shuffled=link.copy()
        shuffled[a]=1+perm
        self.row=t.tensor(link,device=device)
        self.perm=t.tensor(shuffled,device=device)
        self.matrix=t.zeros(len(a)+1,len(b),device=device,dtype=t.float64)
        self.matrix[t.tensor(1+r,device=device),t.tensor(c,device=device)]=t.tensor(w/n,device=device)
        self.meta=dict(edges=len(w),cues=len(a),answers=len(b),moved=int(np.sum(perm!=np.arange(len(a)))))

    def dist(self,q,ix,lut,verify=False):
        # q is never renormalized on I, and absent cues read row zero.
        active=self.matrix[lut[ix]]*q.gather(1,ix)[:,:,None]
        total=active.sum(1)
        two=(active>0).sum(1)>=2
        square=total.square()-active.square().sum(1)
        assert (square[two]>0).all()
        both=t.where(two,square,0.).sqrt()
        if verify:
            ref=t.zeros_like(total)
            for i in range(1,ix.size(1)):
                ref+=2*active[:,i]*active[:,:i].sum(1)
            err=float((both-ref.sqrt()).abs().max())
            assert err<1e-10
            self.meta['sum_error']=max(err,self.meta.get('sum_error',0.))
        outside=q[:,self.out]<q.gather(1,ix[:,-1:])
        return both*outside,total*outside

    def masses(self,q,ix,check=False):
        two,one=self.dist(q,ix,self.row,check)
        perm,_=self.dist(q,ix,self.perm)
        den=one.sum(1,keepdim=True)
        same=one*(two.sum(1,keepdim=True)/den.clamp_min(1.e-100))
        assert (two<=one+1.e-12).all() and (one.sum(1)<=1+1e-10).all()
        assert float((same.sum(1)-two.sum(1)).abs().max())<1.e-12
        return dict(one=one,matched=same,shuffled=perm,test=two)

    def prep(self,p,ip):
        full=p[:,self.out].contiguous()
        part=full*(full>=p.gather(1,ip[:,-1:]))
        return part,full

    def score(self,u,p,T,pair,check=False):
        qmap=family(u,T)[1]
        q=qmap['four']
        ix=prefix(q)
        part,full=pair
        m=self.masses(q,ix,check)
        base=q@p.T
        d=dict(raw=qmap['raw']@p.T,four=base)
        for k,r in m.items():d[k]=base+r@part.T
        d['all']=base+m['test']@full.T
        return d,q,ix,m


def independent(j,v,cues,T,u,p,P):
    _,g,_,s,_=paths('sketchy_'+j)
    def calc(iq,ig):
        ds=Interior([s[k] for k in iq])
        raw,a,_=[t.stack(z).cuda() for z in zip(*(ds[i] for i in range(len(ds))))]
        x=variants(v,raw,a)
        b=visual(v,t.stack([Images(g)[i] for i in ig]).cuda())[2]
        y=post(b.double(),T)
        d,_,_,_=cues.score(x,y,T,cues.prep(y,prefix(y)))
        return t.stack([d[k] for k in KEYS],1)
    # Include cases with actual extra weight before inspecting labels.
    pool=np.linspace(0,len(u)-1,96,dtype=int).tolist()
    d,_,_,_=cues.score(u[pool],p,T,P,True)
    gap=d['test']-d['four']
    rows=gap.amax(1).topk(12).indices
    n=len(rows)
    iq=[pool[k] for k in rows.tolist()]
    best=d['test'][rows].argmax(1).tolist()
    ig=gap[rows].argmax(1).tolist()
    ref=t.stack([d[k][rows] for k in KEYS],1)
    a=t.stack([calc([i],[k])[0,:,0] for i,k in zip(iq,ig)])
    b=calc(iq,ig)
    c=calc(iq[::-1]+iq[:4],best+ig[::-1]+ig)
    g1=calc(iq,best+ig)
    e=calc(iq[::-1]+iq,ig)
    errors=[a-b.diagonal(dim1=0,dim2=2).T,b-ref[:,:,ig],b-c[:n,:,n:2*n].flip([0,2]),
            b-c[:n,:,2*n:].flip(0),b[:4]-c[n:,:,2*n:],b-g1[:,:,n:],g1-ref[:,:,best+ig],
            b-e[n:],b-e[:n].flip(0)]
    mx=t.stack([x.abs().amax(0) if x.ndim==2 else x.abs().amax((0,2)) for x in errors]).amax(0)
    assert float(mx.max())<2.e-4
    return dict(max_abs=dict(zip(KEYS,mx.tolist())),pairs=n,tol=2e-4,
         strict_higher=int((d['test'][rows].amax(1)>d['test'][rows,ig]).sum()),
         changed=int((gap[rows,ig]>0).sum()))


def freeze(j,v):
    _,_,_,B,T,_,sha=features(j)
    T=T.double()
    p=post(B.double(),T)
    n='matched'+j+'.npy'
    sha[n]=verified((n,'matched_encode'))
    u=t.tensor(np.load(n),device=T.device)
    bank=Cues(len(T),T.device)
    ip=prefix(p)
    pair=bank.prep(p,ip)
    ck=independent(j,v,bank,T,u,p,pair)
    print(j,'pixel',ck,bank.meta,flush=True)
    N=len(u)
    allscores={k:p.new_empty(N,len(p)) for k in KEYS}
    q=p.new_empty(N,len(T))
    head=ip.new_empty(N,ip.size(1))
    elig=t.zeros(N,len(bank.out),device=p.device,dtype=t.bool)
    stats=[]
    for z in slices(N,192):
        d,q[z],head[z],w=bank.score(u[z],p,T,pair)
        elig[z]=w['test']>0
        for k in KEYS:allscores[k][z]=d[k]
        stats.append(t.stack([(w['one']>0).sum(1),elig[z].sum(1),w['one'].sum(1),
               w['test'].sum(1),(d['test']>d['four']).sum(1)],1))
    assert t.equal(prefix(q),head)
    obs=t.cat(stats)
    ck['averages']=obs.mean(0).tolist()
    ck['active']=int((obs[:,1]>0).sum())
    ck['bank']=bank.meta
    ck['score_hash']={k:hashlib.sha256(a.cpu().numpy()).hexdigest() for k,a in allscores.items()}
    sha['usf_counts.bin']=SHA
    print(j,'locked',ck['averages'],ck['active'],flush=True)
    return allscores,p,ip,q,head,bank.out,elig,ck,sha



@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    scores,p,ip,q,h,b,elig,ck,sha=freeze(j,v)
    names,L,Y,pi=labels(j)
    ids,sha['label_ids_eval.json']=tags(names,p.device)
    target=ids[Y]
    _,g=classify(h,target)
    lut=t.full((p.size(1),),-1,dtype=t.long,device=p.device)
    lut[b]=t.arange(len(b),device=p.device)
    idx=lut[target.clamp_min(0)]
    has=g['outside']&(idx>=0)
    chosen=has&elig[t.arange(len(Y),device=p.device),idx.clamp_min(0)]
    masks={**g,'answer':has,'chosen':chosen}
    groups={k:int(z.sum()) for k,z in masks.items()}
    print(j,'coverage',groups,flush=True)
    ranks,rows={},{}
    pos=[]
    for z in slices(len(q)):
        # Only this evaluator uses labels. Reproduce X_out exactly for all eligible sketches.
        mat=swap(q[z],h[z],target[z])@p.T
        proposed=(p[:,target[z].clamp_min(0)].T>=p.gather(1,ip[:,-1:]).T)
        x=t.where(proposed&g['outside'][z,None],mat,scores['four'][z])
        r=t.where(chosen[z,None],x,scores['four'][z])
        dd={k:scores[k][z] for k in KEYS}
        dd.update(X_out=x,oracle=r)
        for k,s in dd.items():
            a,rank=measure(s[:,pi],L,Y[z],True)
            if k not in ranks:ranks[k]=t.empty(len(Y),len(L),dtype=t.float32)
            ranks[k][z]=rank
            rows.setdefault(k,[]).append(a)
        y=L[None,:]==Y[z,None]
        changed=dd['test'][:,pi]>dd['four'][:,pi]
        pos.append(t.stack([(changed&y).sum(1),(changed&~y).sum(1),y.sum(1)],1))
    rows={k:t.cat(z) for k,z in rows.items()}
    a={k:v[:,[int(j)-1,int(j)+1,4,5,11]].numpy() for k,v in rows.items()}
    metrics={k:t.mean(t.from_numpy(v),0).tolist() for k,v in a.items()}
    old='name_exchange_'+j+'.json'
    sha[old]=verified((old,'name_exchange'))
    prev=json.loads(Path(old).read_bytes())['metrics']
    ck['replay']=max(float(abs(np.subtract(metrics[k],prev[z])).max())
                     for k,z in [('raw','raw_base'),('four','four_base'),('X_out','four_X_out')])
    assert ck['replay']<1.e-7
    y=Y.cpu().numpy()
    delta={k:[interval(z,y) for z in (a['test']-a[k]).T] for k in KEYS if k!='test'}
    effects={}
    for k in ('one','matched','shuffled','all','test','X_out','oracle'):
        d=a[k][:,0]-a['four'][:,0]
        effects[k]=dict(vs_four=interval(d,y),gain=interval(d.clip(0),y),cost=interval((-d).clip(0),y),
                 wins=int((np.bincount(y,weights=d)>0).sum()),better=int((d>0).sum()),worse=int((d<0).sum()),
                 by_group={name:interval(d*mask.cpu().numpy(),y) for name,mask in masks.items()})
    assert abs(effects['X_out']['by_group']['chosen'][0]-effects['oracle']['vs_four'][0])<1e-8
    classes={n:{k:float(r[y==i,0].mean()) for k,r in a.items()} for i,n in enumerate(names)}
    cp,cn,ng=t.cat(pos).double().mean(0).tolist()
    groups.update(pos_pairs=cp,neg_pairs=cn,npos=ng,nneg=len(p)-ng)
    print(j,'mAP',{k:round(v[0],4) for k,v in metrics.items()},flush=True)
    print(j,'vs four',delta['four'][0],'oracle-only',effects['oracle']['vs_four'],flush=True)
    kd=replay(j,rows,ranks,L,Y)
    save('association_cues',j,dict(metrics=metrics,delta=delta,effects=effects,groups=groups,
          classes=classes,diagnostic_only=['X_out','oracle'],check=ck,kd=kd,inputs=sha,
          seconds=time.monotonic()-start,workers=9,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    model=load()
    for j in '12':run(j,model)
    print('DONE')
