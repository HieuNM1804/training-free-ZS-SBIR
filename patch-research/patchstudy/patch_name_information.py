"""Post-hoc only: compare an exact name and a positive reference when choosing a word distribution."""
import oracle_text_report as ref
from oracle_text_scores import Path,time,json,hashlib,t,np,load_inputs,post,checksum,init,save
from oracle_text_report import bootstrap,pixels
from patch_word_pairs import inputs
from patch_word_removal import tags


def evidence(j,x,q,p,T,folds,gl,y,target,top):
    # All word scores are label-free. The evaluator gathers true-token indices afterwards.
    perm=t.tensor(np.random.default_rng(42).permutation(len(T)),device=T.device)
    L=[t.tensor(gl[f],device=T.device) for f in folds]
    Y=t.tensor(y,device=T.device)
    ix=[t.tensor(f,device=T.device) for f in folds]
    name=t.tensor(target.clip(0),device=T.device)
    choices=[]
    count=[]
    spot=[]
    t0=time.monotonic()
    for i in range(0,len(y),64):
        sl=slice(i,i+64)
        z=t.cat([x[sl],q[sl,None]],1)
        logits=z.double()@T.T
        P=(90*logits).softmax(-1)
        n=len(z)
        words=P.argmax(-1)
        assert np.array_equal(words.cpu().numpy(),top[sl])
        V=P[:,1:50]
        H=V.flatten(0,1)@p.T
        # A word probe is one ID. Every photo on the source fold is a separate probe.
        scores=H.view(n,49,len(gl))
        win=scores.argmax(1)
        def read(a,id):
            return a.gather(2,id[:,None,None].expand(n,49,1)).squeeze(-1)
        def select(id):return read(V,id).argmax(1)+1
        truth=name[sl]
        qid=words[:,50]
        fid=words[:,0]
        direct=select(truth)
        concrete=read(logits[:,1:50],truth).argmax(1)+1
        choices.append(t.stack([direct,concrete,select(qid),select(fid),select(perm[truth])],1))
        row=t.arange(n,device=T.device)
        spot.append(t.stack([truth==qid,truth==fid,(words[:,1:50]==truth[:,None]).any(-1),
                              words[row,direct]==truth,words[row,concrete]==truth],1))
        freq=[]
        for order,l in zip(ix,L):
            best=win.index_select(1,order)
            good=l[None,:]==Y[sl,None]
            def prob(a):
                hist=t.zeros((n,49),device=T.device,dtype=t.double)
                hist.scatter_add_(1,best,a.double())
                return hist/hist.sum(1,keepdim=True)
            freq.append(t.stack([prob(good),prob(~good)],1))
        count.append(t.stack(freq,1))
        if i%4096==0 or i+64>=len(y):
            print(j,min(i+64,len(y)),round(time.monotonic()-t0,1),flush=True)
    opts=dict(zip(('name','cosine','q_token','fp_token','shuffle'),t.cat(choices).cpu().numpy().T))
    for k in ('name','cosine','shuffle'):
        opts[k][target<0]=50
    freq=t.cat(count).cpu().numpy()
    assert np.allclose(freq.sum(-1),1)
    return opts,freq,t.cat(spot).cpu().numpy()


def evaluate(table,opts,freq):
    r=np.arange(len(table))
    a={k:table[r,1,id] for k,id in opts.items()}
    a['p376']=table[:,1,50]
    a['fp']=table[:,0,0]
    a['best_ap']=table[r,1,table[:,1,1:50,0].argmax(1)+1]
    return a


def held(table,opts,freq):
    r=np.arange(len(table))
    out=[]
    for i in (1,2):
        a=evaluate(table[:,3-i],opts,freq)
        tsel=table[:,i,1,1:50,0].argmax(1)+1
        vsel=table[:,i,0,1:50,0].argmax(1)+1
        a['best_ap']=table[r,3-i,1,tsel]
        a['best_image']=table[r,3-i,1,vsel]
        for m,k in enumerate(('one_positive','one_negative')):
            a[k]=(table[:,3-i,1,1:50]*freq[:,i-1,m,:,None]).sum(1)
        out.append(a)
    return {k:.5*(out[0][k]+out[1][k]) for k in out[0]}


def report(a,y,mask,spot):
    ci=bootstrap(y[mask])
    v={k:z[mask] for k,z in a.items()}
    bits=dict(zip(['q_top1','fp_top1','one_of_49','at_name','at_cosine'],spot[mask].T))
    pairs=[('name',k) for k in a if k!='name']+[
            ('q_token','p376'),('fp_token','p376'),('cosine','p376')]
    if 'one_positive' in a:
        pairs.extend([('one_positive','p376'),('one_positive','best_ap')])
    return dict(n=int(mask.sum()),classes=len(np.unique(y[mask])),
        means={k:m.mean(0).tolist() for k,m in v.items()},
        diffs={u+'_minus_'+k:[ci(d) for d in (v[u]-v[k]).T] for u,k in pairs},
        name_top1_pct={k:ci(100.*m) for k,m in bits.items()})


def run(j):
    start=time.monotonic()
    x,h,q,b,T,pi,files,gl,y,sha,prev=load_inputs(j)
    z,meta=inputs(j)
    assert sha==meta['inputs'] and np.array_equal(z['y'],y)
    folds=[z['A'],z['B']]
    assert [hashlib.sha256(v.tobytes()).hexdigest() for v in folds]==meta['partition']['fold_sha']
    table=z['stats']
    target,dh=tags(j,y)
    valid=target>=0
    p=post(b,T)
    opts,freq,spot=evidence(j,x,q,p,T,folds,gl,y,target,z['top'])
    near=z['nearest']
    opts['near_fp']=near
    orig=evaluate(table[:,0],opts,freq)
    hold=held(table,opts,freq)
    fp=orig['fp'][:,0]<50
    qbad=orig['p376'][:,0]<50
    groups=dict(mapped=valid,both_low=valid&fp&qbad,only_fp_low=valid&fp&~qbad,
                only_q_low=valid&~fp&qbad,wrong_top=valid&~spot[:,0],right_top=valid&spot[:,0])
    reports={label:{k:report(v,y,m,spot) for k,m in groups.items()}
             for label,v in [('full',orig),('held',hold)]}
    for label,val in reports.items():
        print(j,label,{k:round(v[0],4) for k,v in val['mapped']['means'].items()},flush=True)
    audit=pixels(j,x,h,q,b,T)
    old=ref.MAIN,ref.selection
    kd={}
    try:
        ref.MAIN=list(opts)
        ref.selection=lambda *_:{k:(1,v) for k,v in opts.items()}
        for i in (1,2):
            kd['held_'+str(i)]=ref.replay(j,table[:,i],table[:,3-i],near,x,q,h,p,T,folds[2-i],gl,y,512)
        kd['full']=ref.replay(j,table[:,0],table[:,0],near,x,q,h,p,T,pi,gl,y,512)
    finally:
        ref.MAIN,ref.selection=old
    save('patch_name_information',j,dict(device=t.cuda.get_device_name(),torch=str(t.__version__),
        seed=42,cache=meta['cache'],inputs=sha,partition=meta['partition'],label_hash_eval=dh,
        pixels=audit,kd_samples=kd,report=reports,all_n=len(y),missing=int((~valid).sum()),
        code=checksum(Path(__file__)),workers=len(opts),seconds=time.monotonic()-start,
        metrics=['AP','P','miss200','first_rank','hits200'],peak=t.cuda.max_memory_allocated(),
        labels='evaluation only, report rows restricted to exact one-token mapping',
        positive='mean metrics for a single uniformly drawn correct photo in the opposite fold',
        negative='same with a single wrong photo',best_ap='via text. Held selects on the opposite fold'))


if __name__=='__main__':
    init()
    with t.inference_mode():
        for j in '12':run(j)
    print('DONE',flush=True)
