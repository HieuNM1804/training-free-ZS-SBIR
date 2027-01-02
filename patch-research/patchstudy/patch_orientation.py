"""Does residual patch grouping reflect a helpful absolute orientation? Original images only."""
from patch_quartets import groups,PAIRS
from direct_ablation import main,grade,record,earlier,deltas
from direct_core import verified,interval,t,np
from fp_reflect_encode import tokens,Images,paths
from ranking_depth import measure,metrics
import time,hashlib

TAGS=('real','rotate','reverse')


def reference():
    # A fixed draw, independent of the gallery and sketch batch order.
    z=np.random.default_rng(42).standard_normal((510,510))
    q,r=t.linalg.qr(t.tensor(z,device='cuda'))
    return q*r.diag().sign()[None,:]


def reflect(p,v):
    return p-2*(p*v).sum(-1,keepdim=True)*v


def controls(x,R):
    _,p,sel,link,_=groups(x)
    p=p.double()
    f=x[:,:1].double()
    def unit(u):
        assert u.norm(dim=-1).min()>1.e-9
        return t.nn.functional.normalize(u,dim=2)
    e=t.eye(2,512,dtype=p.dtype,device=p.device)
    # Householder frame sends FP to e0 and the perpendicular part of the mean to e1.
    a=unit(unit(f)-e[0])
    tmp=reflect(p,a)
    mean=tmp.mean(1,keepdim=True)
    mean[:,:,0]=0
    b=unit(unit(mean)-e[1])
    frame=reflect(tmp,b)
    def restore(tail):
        return reflect(reflect(t.cat([frame[:,:,:2],tail],2),b),a)
    tail=frame[:,:,2:]
    z=t.stack([p,restore(tail@R),restore(-tail)],1)
    ref=p@p.mT
    errs=[(z@z.mT-ref[:,None]).abs().max(),(z@f[:,None].mT-(p@f.mT)[:,None]).abs().max(),
          (z.mean(2)-p.mean(1)[:,None]).abs().max()]
    assert float(max(errs))<1.e-10,errs
    return z.float(),sel,link,[float(e) for e in errs]


def outputs(x,R):
    z,sel,link,errs=controls(x,R)
    groups=t.tensor(PAIRS,device=x.device)
    pairs=z[:,:,groups].mean(4)
    chosen=2*sel[:,4]+sel[:,5]
    side=pairs.flatten(2,3)[t.arange(len(x),device=x.device),:,chosen]
    assert side.shape==(len(x),3,512)
    return dict(fp=x[:,0],**{k:side[:,i] for i,k in enumerate(TAGS)}),z,pairs,sel,link,errs


def verify(j,m,R,s,sel,n=10):
    _,g,_,q,_=paths('sketchy_'+j)
    def get(fs,i):
        ds=Images([fs[k] for k in i])
        return t.stack([ds[k] for k in range(len(i))]).cuda()
    def calc(iq,ig):
        codes,_,_,i,_,_=outputs(tokens(m,get(q,iq)),R)
        h=tokens(m,get(g,ig))[:,0]
        return t.stack(list(codes.values()),1)@h.T,i
    iq=np.linspace(0,len(q)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    ref=t.stack([v[iq] for v in s.values()],1)
    high=ref.argmax(2).flatten().tolist()
    k=len(high)
    alone=[calc([a],[b]) for a,b in zip(iq,ig)]
    a=t.cat([z[0] for z in alone])[:,:,0]
    b,ib=calc(iq,ig)
    d,id_=calc(iq[::-1]+iq[:3],high+ig[::-1]+ig)
    e,ie=calc(iq,high+ig)
    f,if_=calc(iq[::-1]+iq,ig)
    assert all(t.equal(w,ib) for w in (sel[iq],t.cat([z[1] for z in alone]),id_[:n].flip(0),ie,if_[n:]))
    errs=[a-b.diagonal(dim1=0,dim2=2).T,b-ref[:,:,ig],b-d[:n,:,k:k+n].flip([0,2]),b-d[:n,:,k+n:].flip(0),
          b[:3]-d[n:,:,k+n:],b-e[:,:,k:],e-ref[:,:,high+ig],b-f[n:],b-f[:n].flip(0)]
    mx=t.stack([z.abs().amax(0) if z.ndim==2 else z.abs().amax((0,2)) for z in errs]).amax(0)
    assert float(mx.max())<2.e-4,mx
    return dict(max_abs=dict(zip(s,mx.tolist())),pairs=n,tol=2.e-4,identical_choices=True,
      higher=(ref.amax(2)>ref[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist())


def diagnose(j,z,pairs,sel,H,L,Y,maps,prev):
    pi=t.tensor(np.random.default_rng(42).permutation(len(H)),device=H.device)
    vectors=t.cat([z,pairs.flatten(2,3)],2)
    apos=[]
    checks=[]
    for b in range(0,len(z),64):
        sl=slice(b,b+64)
        score=vectors[sl].reshape(-1,512)@H.T
        y=Y[sl].repeat_interleave(30)
        stat,rank=measure(score[:,pi],L,y,True)
        apos.append(stat[:,int(j)-1].reshape(-1,3,10))
        checks.append((rank[:30],y[:30].cpu(),stat[:30,[int(j)-1,int(j)+1]]))
    ranks,ys,ref=[t.cat(a) for a in zip(*checks)]
    kd=100*t.cat(list(metrics.metric_batches(zip(ranks,ys),L.cpu(),0 if j=='1' else 200,100 if j=='1' else 200,6))).double()
    error=float(abs(kd-ref).max())
    assert error<.001
    a=t.cat(apos).numpy()
    ap,pr=a[:,:,:4],a[:,:,4:].reshape(len(z),3,3,2)
    q=sel.cpu().numpy()
    i=np.arange(len(q))
    m,n=q[:,4],q[:,5]
    o=np.sort(ap,axis=-1)
    has=o[:,:,2]-o[:,:,1]>1.e-8
    keep=has.all(1)
    top=ap>=o[:,:,2,None]-1.e-9
    target=top[:,:,np.array(PAIRS)].all(-1).any(-1)
    assert (target.sum(2)[has]==1).all()
    align=target[i,:,m].astype(float)*100
    cp=pr[i,:,m,n]
    alt=pr[i,:,m,1-n]
    win=50*(1+np.sign(cp-alt))
    # For each matching compare best-of-two AP with the exact mean over all three possible matchings.
    best=np.maximum(cp,alt)
    advantage=best-pr.max(3).mean(2)
    assert abs(align[has[:,0],0].mean()-prev['diagnostic_only']['alignment']['strict']['residual'][0])<.001
    assert all(abs(cp[:,k]-maps[tg][:,0]).max()<.001 for k,tg in enumerate(TAGS))
    y=Y.cpu().numpy()
    all_scores=dict(alignment=align,choose=win,edge_value=advantage,side_bound=best,patch_bound=ap.max(2),
             mean_single_patch=ap.mean(2),absolute_gap=abs(cp-alt))
    result={}
    for grp,mask in [('common',keep),('all',np.ones(len(keep),bool))]:
        result[grp]=dict(n=int(mask.sum()),classes=int(len(np.unique(y[mask]))))
        def ci(v):return interval(v[mask],y[mask])
        for k,v in all_scores.items():
            if k=='alignment' and grp=='all':continue
            result[grp][k]={t0:ci(v[:,h]) for h,t0 in enumerate(TAGS)}
            result[grp][k].update({f'real_minus_{t0}':ci(v[:,0]-v[:,h]) for h,t0 in enumerate(TAGS) if h})
    result['eligible_total']=has.sum(0).tolist()
    print(j,'common',result['common']['n'],result['common']['alignment'],'advantage',result['all']['edge_value'],flush=True)
    return result,dict(n=len(kd),err=error)


def run(j,m):
    start=time.monotonic()
    files={'photo'+j+'.npy':'gallery_fp','ce_tokens'+j+'.npy':'ce_tokens'}
    sha={k:verified((k,v)) for k,v in files.items()}
    prev=earlier(j,sha,'patch_quartets')
    H=t.tensor(np.load('photo'+j+'.npy').T.copy(),device='cuda')
    x=t.tensor(np.load('ce_tokens'+j+'.npy'),device='cuda')
    R=reference()
    codes,z,pairs,sel,link,err=outputs(x,R)
    s={k:w.contiguous()@H.T for k,w in codes.items()}
    ck=verify(j,m,R,s,sel)
    ck['ids']=hashlib.sha256(sel.cpu().numpy()).hexdigest()
    assert ck['ids']==prev['check']['ids']
    ck['double_precision_geometry']=err
    ck['float32_max_gram']=float(abs(z@z.mT-(z[:,0]@z[:,0].mT)[:,None]).max())
    assert ck['float32_max_gram']<1.e-5
    print(j,'locked',ck,flush=True)
    rows,ranks,summ,maps,L,Y=grade(j,s)
    for k,o in [('fp','fp'),('real','cohesive')]:
        assert abs(np.subtract(summ[k],prev['metrics'][o])).max()<1.e-7
    diag,check=diagnose(j,z,pairs,sel,H,L,Y,maps,prev)
    comparisons={k:deltas(maps['real']-maps[k],Y.cpu().numpy()) for k in s if k!='real'}
    record('patch_orientation',j,sha,ck,summ,rows,ranks,L,Y,start,contrasts=comparisons,diagnostic_only=diag,extra_kd=check)


if __name__=='__main__':main(run)
