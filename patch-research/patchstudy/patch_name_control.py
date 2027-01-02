"""Evaluation only: remove the word used for choosing a patch; bound the contribution of the rest."""
from oracle_text_scores import Path,time,json,hashlib,t,np,load_inputs,post,checksum,measure,init,save
from oracle_text_report import bootstrap,pixels
from patch_word_pairs import inputs
from patch_word_removal import tags
from patch_text_factor import replay


def evidence(C,Q,B,word,rand):
    row=t.arange(len(Q),device=Q.device)
    i=C.gather(2,word[:,None,None].expand(len(Q),49,1)).squeeze(2).argmax(1)
    P=C[row,i]
    R=C[row,rand]
    cos=B.T.index_select(0,word)
    q0=Q.clone()
    p0=P.clone()
    q0[row,word]=0
    p0[row,word]=0
    base=q0@B.T
    other=p0@B.T
    boost=P[row,word,None]*cos
    full=other+boost
    original=base+Q[row,word,None]*cos
    # Exact additive split of the score, with no second use of the removed ID.
    points=dict(q=original,patch=full,alone=cos,swap=base+boost,
                drop_q=base,drop_patch=other,random=R@B.T,patch_q_mass=other+Q[row,word,None]*cos)
    err=t.stack([(full-P@B.T).abs().max(),(original-Q@B.T).abs().max()])
    return points,err,i+1


def collect(j,x,q,p,T,indices,gl,y,names,top,table):
    labels=[t.tensor(gl[v],device=T.device) for v in indices]
    physical=[t.tensor(v,device=T.device) for v in indices]
    Y=t.tensor(y,device=T.device)
    proposed=t.tensor(top[:,0],device=T.device)
    target=t.tensor(names.clip(0),device=T.device)
    offset=t.tensor(np.random.default_rng(42).integers(1,49,len(y)),device=T.device)
    checks=[[] for _ in indices]
    all_rows=[]
    err=[]
    ref=[]
    t0=time.monotonic()
    for i in range(0,len(y),128):
        sl=slice(i,i+128)
        Q=post(q[sl],T)
        C=post(x[sl,1:],T)
        batch=[]
        for word in (target[sl],proposed[sl]):
            row=t.arange(len(Q),device=T.device)
            best=C.gather(2,word[:,None,None].expand(-1,49,1)).squeeze(2).argmax(1)
            a,d,k=evidence(C,Q,p,word,(best+offset[sl])%49)
            err.append(d)
            assert t.equal(k,best+1)
            s=t.stack(list(a.values()),1).flatten(0,1)
            ys=Y[sl].repeat_interleave(len(a))
            byfold=[]
            for l,(idx,L) in enumerate(zip(physical,labels)):
                val,o=measure(j,s.index_select(1,idx),L,ys)
                byfold.append(val.view(-1,len(a),5))
                if not i%1024:
                    oo=o[:len(a)]
                    rr=t.empty_like(oo,dtype=t.float32)
                    rr.scatter_(1,oo,t.arange(1,len(idx)+1,device=T.device,dtype=t.float32).expand_as(oo))
                    checks[l].append(((1-rr/(len(idx)+1)).cpu(),ys[:len(a)].cpu(),val[:len(a),:2].cpu()))
            batch.append(t.stack(byfold,1))
            ix=np.arange(i,i+len(Q))
            ref.append(float(np.abs(table[ix,:,1,k.cpu().numpy()]-batch[-1][:,:,1].cpu().numpy()).max()))
        all_rows.append(t.stack(batch,1))
        if not i%4096 or i+128>=len(y):
            print(j,min(i+128,len(y)),round(time.monotonic()-t0,1),flush=True)
    delta=float(t.stack(err).max())
    assert delta<1.e-12 and max(ref)<1.e-5,(delta,max(ref))
    out=t.cat(all_rows).cpu().numpy()
    assert out.shape==(len(y),2,3,len(a),5)
    kd=[replay(s,L,j) for s,L in zip(checks,labels)]
    return out,list(a),dict(kd=kd,score_error=delta,original_metrics_error=max(ref))


def summary(vals,y,mask):
    ci=bootstrap(y[mask])
    v={k:z[mask] for k,z in vals.items()}
    pairs=[('patch','q'),('patch','alone'),('patch','swap'),('swap','q'),('drop_patch','drop_q'),
           ('patch_q_mass','q'),('patch','random'),('drop_patch','q'),('alone','q')]
    diffs={u+'_minus_'+k:[ci(d) for d in (v[u]-v[k]).T] for u,k in pairs}
    mass=.5*((v['swap']-v['q'])+(v['patch']-v['patch_q_mass']))
    rest=.5*((v['patch_q_mass']-v['q'])+(v['patch']-v['swap']))
    assert np.allclose(mass+rest,v['patch']-v['q'])
    return dict(n=int(mask.sum()),classes=len(np.unique(y[mask])),
        means={k:m.mean(0).tolist() for k,m in v.items()},diffs=diffs,
        shapley_name=ci(mass[:,0]),shapley_rest=ci(rest[:,0]))


def run(j):
    t0=time.monotonic()
    x,h,q,b,T,pi,files,gl,y,sha,prev=load_inputs(j)
    z,meta=inputs(j)
    assert sha==meta['inputs'] and np.array_equal(z['y'],y)
    table=z['stats']
    names,dh=tags(j,y)
    valid=names>=0
    folds=[z['A'],z['B']]
    assert [hashlib.sha256(v.tobytes()).hexdigest() for v in folds]==meta['partition']['fold_sha']
    audit=pixels(j,x,h,q,b,T)
    a,keys,checks=collect(j,x,q,post(b,T),T,[pi]+folds,gl,y,names,z['top'],table)
    fp=table[:,0,0,0,0]<50
    low=table[:,0,1,50,0]<50
    groups=dict(mapped=valid,both_low=valid&fp&low,only_q_low=valid&~fp&low,only_fp_low=valid&fp&~low)
    report={}
    for split,d in [('full',a[:,:,0]),('held',a[:,:,1:].mean(2))]:
        report[split]={}
        for m,probe in enumerate(('name','fp_word')):
            v={k:d[:,m,l] for l,k in enumerate(keys)}
            report[split][probe]={key:summary(v,y,mask) for key,mask in groups.items()}
            print(j,split,probe,{k:round(z[0],4) for k,z in report[split][probe]['mapped']['means'].items()},flush=True)
    save('patch_name_control',j,dict(device=t.cuda.get_device_name(),torch=str(t.__version__),
        seed=42,cache=meta['cache'],inputs=sha,partition=meta['partition'],label_hash_eval=dh,
        pixels=audit,checks=checks,report=report,all_n=len(y),missing=int((~valid).sum()),
        code=checksum(Path(__file__)),workers=8,seconds=time.monotonic()-t0,
        metrics=['AP','P','miss200','first_rank','hits200'],peak=t.cuda.max_memory_allocated(),
        labels='diagnostic only; exact one-token mapping',
        random='uniformly sampled alternative patch',swap='replace only selector probability in Q',
        patch_q_mass='replace only selector probability in patch by Q',held='mean over photo halves'))


if __name__=='__main__':
    init()
    with t.inference_mode():
        for j in '12':run(j)
    print('DONE',flush=True)
