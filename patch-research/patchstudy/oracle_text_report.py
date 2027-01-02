"""Held-out transfer and KD-SBIR replay of the selected ranks. No oracle is deployable."""
from oracle_text_scores import (Path,time,json,hashlib,t,np,load_inputs,post,scores,
                                checksum,measure,init,save)
from without_fp31 import Readouts,load,Images,paths
from ce_readouts import encode
from tf_sbir import metrics
import multiprocessing as mp

MAIN=['fp','p376','visual_best','visual_to_text','text_best','visual_to_top1','near_text']


def selection(A,near):
    # Input is the selection fold only. Ties go to the first row in grid order.
    n=len(A)
    fp=np.zeros(n,dtype=np.int64)
    q=fp+50
    iv,it,io=[A[:,k,1:50,0].argmax(1)+1 for k in range(3)]
    fv,ft,fo=[A[:,k,:50,0].argmax(1) for k in range(3)]
    return dict(fp=(0,fp),p376=(1,q),q_top1=(2,q),fp_text=(1,fp),fp_top1=(2,fp),
        near_visual=(0,near),near_text=(1,near),near_top1=(2,near),
        visual_best=(0,iv),visual_to_text=(1,iv),visual_to_top1=(2,iv),
        text_best=(1,it),text_to_visual=(0,it),text_to_top1=(2,it),
        top1_best=(2,io),top1_to_text=(1,io),top1_to_visual=(0,io),
        visual50_best=(0,fv),visual50_to_text=(1,fv),visual50_to_top1=(2,fv),
        text50_best=(1,ft),text50_to_visual=(0,ft),top150_best=(2,fo))


def evaluate(A,B,near,top):
    choices=selection(A,near)
    r=np.arange(len(A))
    results={k:B[r,mode,ids] for k,(mode,ids) in choices.items()}
    v=choices['visual_best'][1]
    u=choices['text_best'][1]
    def ties(a,k):
        z=a[:,k,1:50,0]
        return z==z.max(1,keepdims=True)
    iv=tie_v=ties(A,0)
    tie_t=ties(A,1)
    diagnostics=dict(same_location=(v==u),any_tie_overlap=(iv&tie_t).any(1),
        same_top_word=top[r,v]==top[r,u],same_word_as_q=top[r,v]==top[:,50],
        best_visual_tied=iv.sum(1)>1,best_text_tied=tie_t.sum(1)>1,
        best_visual_is_text_winner=tie_t[r,v-1],best_text_is_visual_winner=iv[r,u-1],
        visual50_chose_fp=choices['visual50_best'][1]==0,
        text50_chose_fp=choices['text50_best'][1]==0,
        visual_to_text_beats_p376=results['visual_to_text'][:,0]>results['p376'][:,0]+1.e-9)
    # Check sensitivity to visual ties with no use of the held-out fold to break ties.
    w=tie_v/tie_v.sum(1,keepdims=True)
    results['visual_to_text_uniform_tie']=(w[:,:,None]*B[:,1,1:50]).sum(1)
    return results,{k:v.astype(float)*100 for k,v in diagnostics.items()}


def bootstrap(y):
    cl,ix=np.unique(y,return_inverse=True)
    w=np.random.default_rng(42).multinomial(len(cl),np.full(len(cl),1/len(cl)),10000)
    n=w@np.bincount(ix)
    def ci(x):
        vals=(w@np.bincount(ix,weights=x))/n
        return [float(x.mean()),*np.quantile(vals,[.025,.975]).tolist()]
    return ci


def summarize(res,diagnostics,y,mask):
    a={k:v[mask] for k,v in res.items()}
    cl=y[mask]
    ci=bootstrap(cl)
    def diff(u,v):return [ci(z) for z in (a[u]-a[v]).T]
    pairs=[('visual_to_text','p376'),('visual_to_text','visual_best'),('visual_to_text','near_text'),
           ('visual_to_text','fp_text'),('visual_to_top1','q_top1'),('text_best','p376'),
           ('text_best','visual_to_text'),('text_best','visual_best'),('text_best','text_to_visual'),
           ('top1_best','q_top1'),('visual_to_text_uniform_tie','visual_to_text')]
    return dict(n=len(cl),classes=len(np.unique(cl)),metrics={k:v.mean(0).tolist() for k,v in a.items()},
        paired={u+'_minus_'+v:diff(u,v) for u,v in pairs},
        pct={k:ci(v[mask]) for k,v in diagnostics.items()})


def pixels(j,x,h,q,b,T):
    m=Readouts(load())
    _,g,_,qs,_=paths('sketchy_'+j)
    def raw(ds,ix):
        z=Images([ds[i] for i in ix])
        return t.stack([z[i] for i in range(len(ix))]).cuda()
    def read(a):
        u=(a.permute(0,3,1,2).contiguous().float()/255-m.mu)/m.sd
        return encode(m.v,u)
    def calc(i,k):
        a=raw(qs,i)
        f,Q,_,_=read(a)
        w,v=m.read(m.stem(a))
        z=t.cat([m.message(m.pool(w,v))[:,None],m.message(v)],1)
        assert float(abs(f-z[:,0]).max())<2.e-5
        H,_,B,_=read(raw(g,k))
        s,top=scores(z,Q,H,post(B,T),T)
        return t.stack([v.double().view(len(i),51,-1) for v in s],1),top
    n=8
    iq=np.linspace(0,len(x)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    base,word=scores(x[iq],q[iq],h,post(b,T),T)
    ref=t.stack([v.double().view(n,51,-1) for v in base],1)
    high=ref.amax(2).argmax(2).flatten().tolist()
    k=len(high)
    singles=[calc([i],[l]) for i,l in zip(iq,ig)]
    a=t.cat([v[0] for v in singles])[:,:,:,0]
    z,wt=calc(iq,ig)
    c,wc=calc(iq[::-1]+iq[:3],high+ig[::-1]+ig)
    d,wd=calc(iq,high+ig)
    e,we=calc(iq[::-1]+iq,ig)
    for test in [word,t.cat([v[1] for v in singles]),wc[:n].flip(0),wd,we[n:],we[:n].flip(0)]:
        assert t.equal(test,wt)
    assert t.equal(wc[n:],wt[:3])
    errors=[a-z.diagonal(dim1=0,dim2=3).permute(2,0,1),z-ref[:,:,:,ig],
            z-c[:,:,:,k:k+n][:n].flip([0,3]),z-c[:n,:,:,k+n:].flip(0),z[:3]-c[n:,:,:,k+n:],
            z-d[:,:,:,k:],d-ref[:,:,:,high+ig],z-e[n:],z-e[:n].flip(0)]
    err=t.stack([v.abs().reshape(len(v),3,-1).amax((0,2)) for v in errors]).amax(0)
    print(j,'pixels',err.tolist(),flush=True)
    assert float(err.max())<2.e-4
    return dict(max_abs=err.tolist(),pairs=n,tol=2.e-4,tokens=51,top_words_equal=True,
       higher=(ref.amax((2,3))>ref[:,:,:,ig].diagonal(dim1=0,dim2=3).amax(1).T).sum(0).tolist())


def official(key):
    scores,refs,L,Y,j=_task
    it=metrics.metric_batches(zip(scores[key],Y),L,0 if j=='1' else 200,100 if j=='1' else 200,1)
    got=100*t.cat(list(it)).double()
    err=float(abs(got-refs[key]).max())
    assert err<.001,(key,err)
    return dict(n=len(got),max_abs=err,mean=got.mean(0).tolist())


def replay(j,A,B,near,x,q,h,p,T,idx,gl,y,limit=None):
    # Gather logits again from the raw representations and verify the selected rankings.
    # Use monotone rank scores to keep the locked tie order for TorchMetrics.
    global _task
    options=selection(A,near)
    n=len(y)
    use=np.arange(n) if limit is None else np.linspace(0,n-1,limit,dtype=int)
    row=np.arange(n)
    gallery=t.tensor(idx,device=x.device)
    L=t.tensor(gl[idx],device=x.device)
    Y=t.tensor(y[use],device=x.device)
    ranks={}
    truth={}
    redo={}
    table=t.cat([x,q[:,None]],1)
    for name in MAIN:
        mode,ids=options[name]
        v=table[row[use],ids[use]]
        target=B[use,mode,ids[use]]
        truth[name]=t.from_numpy(target[:,:2].copy())
        ranks[name]=t.empty((len(use),len(idx)),dtype=t.float32)
        err=[]
        for i in range(0,len(use),512):
            z=v[i:i+512]
            if mode==0:s=z@h.T
            elif mode==1:s=post(z,T)@p.T
            else:s=p.T.index_select(0,post(z,T).argmax(1))
            val,order=measure(j,s.index_select(1,gallery),L,Y[i:i+512])
            diff=abs(val.cpu()-t.from_numpy(target[i:i+512]))
            err.append(diff)
            rank=t.empty_like(order,dtype=t.float32)
            rank.scatter_(1,order,t.arange(1,len(idx)+1,device=x.device,dtype=t.float32).expand_as(order))
            ranks[name][i:i+512]=(1.-rank/(len(idx)+1)).cpu()
        dx=t.cat(err)
        redo[name]=dict(mean=dx.mean(0).tolist(),maximum=dx.amax(0).tolist())
        assert float(dx[:,:2].mean(0).max())<.001,(name,redo[name])
        # Exact verification uses the same stored order for the selected rows.
        if float(dx[:,:2].max())>=.0001:
            bad=t.where(dx[:,:2].amax(1)>=.0001)[0].tolist()
            for k in bad:
                original=int(use[k])
                start=(original//64)*64
                sl=slice(start,start+64)
                all_scores,_=scores(x[sl],q[sl],h,p,T)
                one=all_scores[mode][(original-start)*51+ids[original]]
                val,order=measure(j,one[None,gallery],L,Y[k:k+1])
                assert float(abs(val.cpu()-t.from_numpy(target[k])).max())<1.e-7
                r=t.empty_like(order,dtype=t.float32)
                r.scatter_(1,order,t.arange(1,len(idx)+1,device=x.device,dtype=t.float32).expand_as(order))
                ranks[name][k]=(1.-r[0]/(len(idx)+1)).cpu()
            redo[name]['original_shape_checks']=len(bad)
    _task=(ranks,truth,L.cpu(),Y.cpu(),j)
    try:
        with mp.get_context('fork').Pool(processes=min(9,len(ranks))) as pool:
            kd=dict(zip(ranks,pool.map(official,list(ranks))))
    finally:
        _task=None
    print(j,'KD',len(use),len(idx),max(z['max_abs'] for z in kd.values()),flush=True)
    return dict(official=kd,recomputed=redo)


def run(j):
    start=time.monotonic()
    path=Path('oracle_text_rows_'+j+'.npz')
    src=Path('oracle_text_scores_'+j+'.json')
    meta=json.loads(src.read_text())
    assert checksum(src) in Path('oracle_text_scores.log').read_text() and checksum(path)==meta['cache']
    x,h,q,b,T,pi,files,gl,y,sha,prev=load_inputs(j)
    assert sha==meta['inputs']
    z=np.load(path)
    assert np.array_equal(z['y'],y)
    stats,near,top=z['stats'],z['nearest'],z['top']
    folds=[z['A'],z['B']]
    assert [hashlib.sha256(v.tobytes()).hexdigest() for v in folds]==meta['partition']['fold_sha']
    full,diag=evaluate(stats[:,0],stats[:,0],near,top)
    cross=[evaluate(stats[:,i],stats[:,3-i],near,top) for i in (1,2)]
    held,held_diag=[{k:(a[k]+b_[k])*.5 for k in a} for a,b_ in zip(*cross)]
    for key in ('fp','p376'):
        assert abs(held[key].mean(0)-prev['fold_metrics'][key]).max()<.001
    fp=full['fp'][:,0]<50
    p=full['p376'][:,0]<50
    report={}
    for label,rows,extra in [('full',full,diag),('held_out',held,held_diag)]:
        report[label]={k:summarize(rows,extra,y,mask) for k,mask in
            [('all',y>=0),('both_under50',fp&p),('fp_only_under50',fp&~p),('p376_only_under50',~fp&p)]}
        print(j,label,{k:round(v[0],4) for k,v in report[label]['all']['metrics'].items()},flush=True)
    ck=pixels(j,x,h,q,b,T)
    p=post(b,T)
    kd={}
    for i in (1,2):
        kd['held_'+str(i)]=replay(j,stats[:,i],stats[:,3-i],near,x,q,h,p,T,folds[2-i],gl,y,512)
    kd['full']=replay(j,stats[:,0],stats[:,0],near,x,q,h,p,T,pi,gl,y)
    save('oracle_text_report',j,dict(inputs=sha,cache_sha=meta['cache'],score_sha=checksum(src),
         seed=42,device=t.cuda.get_device_name(),partition=meta['partition'],pixel=ck,kd=kd,
         columns=['mAP','P@K','miss200_pct','first_rank','hits200'],report=report,
         workers=len(MAIN),bootstrap_by_class=10000,seconds=time.monotonic()-start,
         peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    with t.inference_mode():
        for j in '12':run(j)
    print('DONE',flush=True)
