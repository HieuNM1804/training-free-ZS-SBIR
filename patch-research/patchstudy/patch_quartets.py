"""Balanced 2+2 matching of the four closest original-image FP patches."""
from direct_ablation import main,grade,record,earlier,deltas
from direct_core import verified,interval,t,np
from fp_reflect_encode import tokens,Images,paths
from ranking_depth import measure,metrics
import time,hashlib

KEYS=('fp','near_two','four','cohesive','opposite')
PAIRS=(((0,1),(2,3)),((0,2),(1,3)),((0,3),(1,2)))


def groups(x):
    r=t.arange(len(x),device=x.device)
    f=x[:,0]
    raw=x[:,1:]
    angle=(raw*f[:,None]).sum(2)
    ids=angle.argsort(dim=1,descending=True,stable=True)[:,:4]
    p=raw[r[:,None],ids]
    d=p-angle.gather(1,ids)[:,:,None]*f[:,None]
    assert (d.norm(dim=-1)>1.e-6).all()
    d=t.nn.functional.normalize(d,dim=2)
    table=t.tensor(PAIRS,device=x.device)
    a,b=table.unbind(2)
    links=(d[:,a]*d[:,b]).sum(-1)
    # Equal vertex degrees ensure that per-node additive preferences cannot decide the matching.
    xy=t.stack([ids//7,ids%7],2)
    geometry=-(xy[:,a]-xy[:,b]).square().sum(3)
    best=links.sum(2).argmax(1)
    tight=links[r,best].argmax(1)
    u=table[best,tight]
    v=table[best,1-tight]
    def pool(idx):
        return p[r[:,None],idx].mean(1)
    codes=t.stack([f,p[:,:2].mean(1),p.mean(1),pool(u),pool(v)],1)
    selection=t.cat([ids,best[:,None],tight[:,None]],1)
    return codes,p,selection,links,geometry


def verify(j,m,H,s,sel,n=12):
    _,g,_,q,_=paths('sketchy_'+j)
    def get(fs,i):
        ds=Images([fs[k] for k in i])
        return t.stack([ds[k] for k in range(len(i))]).cuda()
    def calc(iq,ig):
        codes,_,i,_,_=groups(tokens(m,get(q,iq)))
        h=tokens(m,get(g,ig))[:,0]
        return codes@h.T,i
    iq=np.linspace(0,len(q)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    ref=t.stack([s[k][iq] for k in KEYS],1)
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
    return dict(max_abs=dict(zip(KEYS,mx.tolist())),pairs=n,tol=2.e-4,identical_choices=True,
      higher=(ref.amax(2)>ref[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist())


def describe(ap,maps,y,choices,links,geo,pair_ap):
    # True ties at the split between the 2nd and 3rd patch are omitted for alignment only.
    good=np.sort(ap,axis=1)[:,::-1]
    use=(good[:,1]-good[:,2])>1.e-8
    high=(ap>=good[:,1,None]-1.e-9)
    pairs=np.array(PAIRS)
    label_pair=high[:,pairs].all(3).any(2)
    assert (label_pair[use].sum(1)==1).all()
    def hit(mat):
        best=mat==mat.max(1,keepdims=True)
        return 100*(label_pair*best).sum(1)/best.sum(1)
    vote=hit(links.sum(2))
    pos=hit(geo.sum(2))
    first=label_pair[:,0]*100.
    align={}
    for tag,mask in [('strict',use),('clear',use&((good[:,1]-good[:,2])>=10))]:
        align[tag]=dict(n=int(mask.sum()),eligible_classes=len(np.unique(y[mask])),**{k:interval(z[mask],y[mask]) for k,z in
             [('residual',vote),('position',pos),('rank',first),('vs_position',vote-pos),('vs_rank',vote-first)]})
    r=np.arange(len(ap))
    a=maps['cohesive'][:,0]
    b=maps['opposite'][:,0]
    base=maps['fp'][:,0]
    j=choices[:,4]
    side=choices[:,5]
    assert max(abs(pair_ap[r,j,side]-a).max(),abs(pair_ap[r,j,1-side]-b).max())<.001
    c=pair_ap.max(2)
    pair_peak=c[r,j]
    random_peak=c.mean(1)
    best=np.maximum(pair_peak,base)
    ceiling={k:dict(ap=interval(v,y),gain=interval(v-base,y)) for k,v in
        [('known_side',pair_peak),('side_or_fp',best),('random_partition_known_side',random_peak),
         ('best_of_six',c.max(1)),('best_of_four_patches',good[:,0]),('fixed_partition_known_side',c[:,0])]}
    same=abs(a-b)<1.e-9
    known=100.*(a>b+1.e-9)+50.*same
    return dict(alignment=align,oracle=ceiling,vs_random_best_side=interval(pair_peak-random_peak,y),
        better_side=interval(known,y),closer_pair_chosen=interval(100.*(side==0),y),
        same_as_fixed=interval(100.*(j==0),y),
        cohesive_at_least_fp=interval(100.*(a>=base),y),
        ties=int(same.sum()),ap_gap=interval(abs(a-b),y))


def diagnostics(j,p,H,maps,Y,L,sel,links,geo):
    pi=t.tensor(np.random.default_rng(42).permutation(len(H)),device=H.device)
    mat=t.tensor(PAIRS,device=H.device)
    allpairs=p[:,mat].mean(3).flatten(1,2)
    vectors=t.cat([p,allpairs],1)
    aps=[]
    refs=[]
    for b in range(0,len(p),160):
        sl=slice(b,b+160)
        v=vectors[sl].flatten(0,1)@H.T
        y=Y[sl].repeat_interleave(10)
        stat,rank=measure(v[:,pi],L,y,True)
        aps.append(stat[:,int(j)-1].view(-1,10))
        refs.append((rank[:10],y[:10].cpu(),stat[:10,[int(j)-1,int(j)+1]]))
    ranks,ys,ref=[t.cat(a) for a in zip(*refs)]
    kd=100*t.cat(list(metrics.metric_batches(zip(ranks,ys),L.cpu(),0 if j=='1' else 200,100 if j=='1' else 200,6))).double()
    error=float(abs(kd-ref).max())
    assert error<.001
    a=t.cat(aps).numpy()
    return describe(a[:,:4],maps,Y.cpu().numpy(),sel.cpu().numpy(),links.cpu().numpy(),geo.cpu().numpy(),
                    a[:,4:].reshape(-1,3,2)),dict(n=len(ref),max_abs=error)


def run(j,m):
    start=time.monotonic()
    files={'photo'+j+'.npy':'gallery_fp','ce_tokens'+j+'.npy':'ce_tokens'}
    sha={k:verified((k,v)) for k,v in files.items()}
    prev=earlier(j,sha,'coalition_grade')
    H=t.tensor(np.load('photo'+j+'.npy').T.copy(),device='cuda')
    x=t.tensor(np.load('ce_tokens'+j+'.npy'),device='cuda')
    codes,p,sel,links,geo=groups(x)
    s={k:codes[:,i].contiguous()@H.T for i,k in enumerate(KEYS)}
    ck=verify(j,m,H,s,sel)
    ck['ids']=hashlib.sha256(sel.cpu().numpy()).hexdigest()
    print(j,'locked',ck,flush=True)
    rows,ranks,metrics_out,maps,L,Y=grade(j,s)
    assert abs(np.subtract(metrics_out['fp'],prev['metrics']['fp'])).max()<1.e-7
    vs={k:deltas(maps['cohesive']-maps[k],Y.cpu().numpy()) for k in KEYS if k!='cohesive'}
    d,audit=diagnostics(j,p,H,maps,Y,L,sel,links,geo)
    print(j,'group',d['alignment']['strict'],'side',d['better_side'],'oracle',d['oracle']['known_side'],flush=True)
    record('patch_quartets',j,sha,ck,metrics_out,rows,ranks,L,Y,start,contrasts=vs,diagnostic_only=d,extra_kd=audit)


if __name__=='__main__':main(run)
