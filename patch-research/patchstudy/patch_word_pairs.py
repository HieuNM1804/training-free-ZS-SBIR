"""Select one patch from a single sketch by FP support for promotions at matched Q ranks."""
import math
import oracle_text_report as ref
from oracle_text_scores import Path,time,json,hashlib,t,np,load_inputs,post,checksum,init,save
from oracle_text_report import bootstrap,Readouts,load,Images,paths,encode


def sign_table(device):
    # Exact binomial survival probabilities for n <= 32. Use as scores only.
    tab=[[sum(math.comb(n,k) for k in range(w,n+1))/(2**n)
          for w in range(33)] for n in range(33)]
    return t.tensor(tab,device=device,dtype=t.float64)


def choose(x,q,T):
    n=len(x)
    v=x[:,1:].double()
    f=x[:,0].double()
    fq=f@T.T
    order=(q.double()@T.T).argsort(dim=-1,descending=True,stable=True)
    rank=t.empty_like(order).scatter_(1,order,t.arange(len(T),device=T.device).expand_as(order))
    top=(v@T.T).topk(32,dim=-1).indices
    r=rank.gather(1,top.flatten(1)).view_as(top)
    other=r.bitwise_xor(1)
    c=order.gather(1,other.clamp_max(len(T)-1).flatten(1)).view_as(top)
    ok=(r>=32)&(other<len(T))&~(other[:,:,:,None]==r[:,:,None,:]).any(-1)
    tab=sign_table(T.device)
    def votes(values):
        def at(u):return values.gather(1,u.flatten(1)).view_as(u)
        d=at(top)-at(c)
        valid=ok&(d!=0)
        return valid.sum(-1),(valid&(d>0)).sum(-1)
    trials,yes=votes(fq)
    permutation=np.random.default_rng(42).permutation(len(T))
    trials0,yes0=votes(fq[:,permutation])
    tails=tab[trials,yes]
    count=(r>=32).sum(-1)
    ids=dict(pairs=tails.argmin(1),reverse=tab[trials,trials-yes].argmin(1),
             shuffle=tab[trials0,yes0].argmin(1),most_new=count.argmax(1),
             near_q=(v*q[:,None].double()).sum(-1).argmax(1),
             near_fp=(v*f[:,None]).sum(-1).argmax(1))
    support=dict(tails=tails,trials=trials,yes=yes,count=count)
    return {k:i+1 for k,i in ids.items()},support


def from_pixels(j,x,q,b,T,ids):
    model=Readouts(load())
    _,g,_,qs,_=paths('sketchy_'+j)
    def read(ds,i):
        a=Images([ds[k] for k in i])
        z=t.stack([a[k] for k in range(len(i))]).cuda()
        e=encode(model.v,(z.permute(0,3,1,2).contiguous().float()/255-model.mu)/model.sd)
        return z,e
    def calc(i,k):
        z,(F,Q,_,_)=read(qs,i)
        _,v=model.read(model.stem(z))
        feat=t.cat([F[:,None],model.message(v)],1)
        chosen=choose(feat,Q,T)[0]['pairs']
        assert chosen.tolist()==ids[i].tolist(),(chosen.tolist(),ids[i].tolist())
        _,(_,_,B,_)=read(g,k)
        return post(feat[t.arange(len(i)),chosen],T)@post(B,T).T
    n=8
    iq=np.linspace(0,len(x)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    raw=post(x[iq,ids[iq]],T)@post(b,T).T
    high=raw.argmax(1).tolist()
    a=t.stack([calc([i],[k])[0,0] for i,k in zip(iq,ig)])
    z=calc(iq,ig)
    u=calc(iq[::-1]+iq[:2],high+ig+ig[::-1])
    d=calc(iq,high+ig)
    e=calc(iq[::-1]+iq,ig)
    err=max(float(s.abs().max()) for s in [a-z.diagonal(),z-raw[:,ig],
        z-u[:n,n:2*n].flip(0),z-u[:n,2*n:].flip([0,1]),z[:2]-u[n:,n:2*n],
        z-d[:,n:],d-raw[:,high+ig],z-e[n:],z-e[:n].flip(0)])
    assert err<2.e-4
    return dict(max_abs=err,tol=2.e-4,identical_patch=True,n=n,
                higher=int((raw.amax(1)>raw[:,ig].diagonal()).sum()))


def inputs(j):
    path=Path('oracle_text_rows_'+j+'.npz')
    src=Path('oracle_text_scores_'+j+'.json')
    meta=json.loads(src.read_text())
    assert checksum(src) in Path('oracle_text_scores.log').read_text() and checksum(path)==meta['cache']
    z=np.load(path)
    return z,meta


def summary(a,y,mask):
    ci=bootstrap(y[mask])
    values={k:v[mask] for k,v in a.items()}
    def diff(u,v):return [ci(z) for z in (values[u]-values[v]).T]
    return dict(n=int(mask.sum()),classes=len(np.unique(y[mask])),
      means={k:v.mean(0).tolist() for k,v in values.items()},
      paired={k:diff('pairs',k) for k in values if k!='pairs'},
      switch_minus_q=diff('switch','p376'),
      missed_to_hit=int(((values['p376'][:,2]>0)&(values['pairs'][:,2]==0)).sum()),
      hit_to_missed=int(((values['p376'][:,2]==0)&(values['pairs'][:,2]>0)).sum()))


def diagnostic(stats,info,picks,y,mask):
    r=np.flatnonzero(mask)
    ap=stats[r,1,1:50,0]
    i=picks['pairs'][r]-1
    row=np.arange(len(i))
    ci=bootstrap(y[mask])
    t,ct,win,new=[info[k][r] for k in ['tails','trials','yes','count']]
    oracle=ap.argmax(1)
    def support(ix):
        return dict(yes=float(win[row,ix].mean()),total=float(ct[row,ix].mean()),
                    promoted=float(new[row,ix].mean()),tail=float(t[row,ix].mean()))
    return dict(selected=support(i),best=support(oracle),
        pct_tie=ci(100.*((t==t.min(1,keepdims=True)).sum(1)>1)),
        pct_near_fp=ci(100.*(picks['near_fp'][r]-1==i)),
        pct_near_q=ci(100.*(picks['near_q'][r]-1==i)),
        avg_chosen_rank=ci(1.+(ap>ap[row,i,None]).sum(1)),
        pct_chosen_top3=ci(100.*((ap>ap[row,i,None]).sum(1)<3)),
        pct_chose_argmax=ci(100.*(oracle==i)),
        pct_random_argmax=100/49,mean_oracle_rank_by_stat=ci(
            1.+(t<t[row,oracle,None]).sum(1)+.5*((t==t[row,oracle,None]).sum(1)-1)))


def run(j):
    start=time.monotonic()
    x,h,q,b,T,pi,files,gl,y,sha,prev=load_inputs(j)
    z,meta=inputs(j)
    assert sha==meta['inputs'] and np.array_equal(z['y'],y)
    batches=[choose(u,v,T) for u,v in zip(x.split(64),q.split(64))]
    picks,info=[{k:t.cat([a[g][k] for a in batches]).cpu().numpy() for k in batches[0][g]}
                for g in (0,1)]
    del batches
    near=z['nearest']
    near_disagreement=int((picks['near_fp']!=near).sum())
    picks['near_fp']=near
    audit=from_pixels(j,x,q,b,T,picks['pairs'])
    print(j,'pixel audit',audit,flush=True)
    r=np.arange(len(y))
    table=z['stats'][:,0]
    options={k:(1,v) for k,v in picks.items()}
    options.update(fp=(0,r*0),p376=(1,r*0+50))
    results={k:table[r,m,i] for k,(m,i) in options.items()}
    results['switch']=np.where(results['pairs'][:,:1]>results['p376'][:,:1],
                               results['pairs'],results['p376'])
    fp=results['fp'][:,0]<50
    p=results['p376'][:,0]<50
    groups=dict(full=np.ones(len(y),bool),both_low=fp&p,only_fp_low=fp&~p,only_q_low=~fp&p)
    report={k:summary(results,y,mask) for k,mask in groups.items()}
    diag={k:diagnostic(table,info,picks,y,mask) for k,mask in groups.items()}
    print(j,'mAP',{k:round(v[0],4) for k,v in report['full']['means'].items()},flush=True)
    orig=ref.MAIN,ref.selection
    try:
        ref.MAIN=list(options)
        ref.selection=lambda *_:options
        kd=ref.replay(j,table,table,near,x,q,h,post(b,T),T,pi,gl,y)
    finally:
        ref.MAIN,ref.selection=orig
    save('patch_word_pairs',j,dict(device=t.cuda.get_device_name(),torch=str(t.__version__),
        seed=42,tie='first grid index',top=32,inputs=sha,cache=meta['cache'],audit=audit,
        kd=kd,near_precision_disagreements=near_disagreement,report=report,diag=diag,
        seconds=time.monotonic()-start,workers=len(options),
        metrics=['AP','P','miss200','first_rank','hits200'],switch='labelled upper bound per sketch',
        code=checksum(Path(__file__)),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    with t.inference_mode():
        for j in '12':run(j)
    print('DONE',flush=True)
