"""Keep all 49 lexical weights per word but disrupt their grouping within a sketch.

Everything involving AP selection is diagnostic only. Column permutations are fixed
before seeing any input, reused across both benchmarks, and applied inside each sketch.
"""
from oracle_text_scores import Path,time,json,hashlib,t,np,load_inputs,post,checksum,measure,init,save
from oracle_text_report import bootstrap,Readouts,load,Images,paths,encode
from patch_text_factor import replay
from patch_word_pairs import inputs


def maps(size,device):
    rng=np.random.default_rng(42)
    halves=np.array_split(rng.permutation(size),2)
    a=rng.permutation(49)
    b=rng.permutation(49)
    block=np.repeat(a[:,None],size,axis=1)
    block[:,halves[1]]=b[:,None]
    cols=rng.permuted(np.broadcast_to(np.arange(49)[:,None],(49,size)),axis=0)
    assert np.all(cols.shape==(49,size))
    whole=np.repeat(a[:,None],size,axis=1)
    result={}
    hashes={}
    for name,m in [('whole',whole),('halves',block),('words',cols)]:
        assert np.all(np.sort(m,axis=0)==np.arange(49)[:,None])
        hashes[name]=hashlib.sha256(m.astype('<i8').tobytes()).hexdigest()
        result[name]=t.tensor(m,device=device)
    return result,hashes


def move(a,index):
    # A different positive total per row is immaterial for ranking its photos.
    return a.gather(1,index.expand_as(a))


def pixels(j,x,b,T,maps):
    model=Readouts(load())
    _,g,_,qs,_=paths('sketchy_'+j)
    def raw(ds,i):
        a=Images([ds[k] for k in i])
        return t.stack([a[k] for k in range(len(i))]).cuda()
    def calc(i,k):
        _,v=model.read(model.stem(raw(qs,i)))
        w=post(model.message(v),T)
        a=raw(g,k)
        _,_,B,_=encode(model.v,(a.permute(0,3,1,2).contiguous().float()/255-model.mu)/model.sd)
        P=post(B,T)
        return t.stack([move(w,m)@P.T for m in maps.values()],1)
    n=8
    iq=np.linspace(0,len(x)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    prob=post(x[iq,1:],T)
    p=post(b,T)
    ref=t.stack([move(prob,m)@p.T for m in maps.values()],1)
    high=ref.amax(2).argmax(2).flatten().tolist()
    d=len(high)
    a=t.stack([calc([i],[k])[0,:,:,0] for i,k in zip(iq,ig)])
    z=calc(iq,ig)
    u=calc(iq[::-1]+iq[:2],high+ig+ig[::-1])
    other=calc(iq,high+ig)
    e=calc(iq[::-1]+iq,ig)
    err=max(float(s.abs().max()) for s in [a-z.diagonal(dim1=0,dim2=3).permute(2,0,1),
        z-ref[:,:,:,ig],z-u[:n,:,:,d:d+n].flip(0),z-u[:n,:,:,d+n:].flip([0,3]),
        z[:2]-u[n:,:, :,d:d+n],z-other[:,:,:,d:],other-ref[:,:,:,high+ig],
        z-e[n:],z-e[:n].flip(0)])
    assert err<2.e-4
    return dict(tol=2.e-4,n=n,max_abs=err,
        higher=(ref.amax((2,3))>ref[:,:,:,ig].diagonal(dim1=0,dim2=3).amax(1).T).sum(0).tolist())


def estimate(j,x,b,T,folds,gl,y,control):
    photos=post(b,T)
    indices=[t.tensor(a,device=T.device) for a in folds]
    labels=[t.tensor(gl[a],device=T.device) for a in folds]
    Y=t.tensor(y,device=T.device)
    start=time.monotonic()
    samples=[[],[]]
    blocks=[]
    sums=[]
    for i in range(0,len(y),64):
        z=post(x[i:i+64,1:],T)
        ys=Y[i:i+64].repeat_interleave(49)
        both=[]
        mass=[]
        for name in ['halves','words']:
            v=move(z,control[name])
            mass.append(v.sum(-1))
            assert float((v.sum(1)-z.sum(1)).abs().max())<1.e-11
            s=v.flatten(0,1)@photos.T
            parts=[]
            for f,(ix,L) in enumerate(zip(indices,labels)):
                a,o=measure(j,s.index_select(1,ix),L,ys)
                parts.append(a.view(-1,49,5))
                if i%1024==0:
                    r=o[:49]
                    rr=t.empty_like(r,dtype=t.float32)
                    rr.scatter_(1,r,t.arange(1,len(ix)+1,device=T.device,dtype=t.float32).expand_as(r))
                    samples[f].append(((1-rr/(len(ix)+1)).cpu(),ys[:49].cpu(),a[:49,:2].cpu()))
            both.append(t.stack(parts,1))
            del s,v
        blocks.append(t.stack(both,1))
        sums.append(t.stack(mass,1))
        if i%4096==0 or i+64>=len(y):
            t.cuda.synchronize()
            print(j,min(i+64,len(y)),round(time.monotonic()-start,1),flush=True)
    a=t.cat(blocks).cpu().numpy()
    w=t.cat(sums).cpu().numpy()
    assert a.shape==(len(y),2,2,49,5) and np.isfinite(a).all() and (w>0).all()
    kd=[replay(sample,L,j) for sample,L in zip(samples,labels)]
    return a,w,kd


def held(a):
    r=np.arange(len(a))
    return .5*sum(a[r,1-i,a[:,i,:,0].argmax(1)] for i in (0,1))


def report(res,mask,y):
    ci=bootstrap(y[mask])
    vals={k:v[mask] for k,v in res.items()}
    pairs=[('orig',k) for k in ['q','halves','words','whole']]+[
           ('halves','words'),('words','q'),('uniform_orig','uniform_words'),
           ('uniform_orig','uniform_halves'),('same_orig','same_words')]
    return dict(n=int(mask.sum()),classes=len(np.unique(y[mask])),
        means={k:v.mean(0).tolist() for k,v in vals.items()},
        diff={u+'_minus_'+v:[ci(a) for a in (vals[u]-vals[v]).T] for u,v in pairs})


def run(j):
    start=time.monotonic()
    x,h,q,b,T,pi,files,gl,y,sha,prev=load_inputs(j)
    z,meta=inputs(j)
    assert sha==meta['inputs'] and np.array_equal(z['y'],y)
    folds=[z['A'],z['B']]
    assert [hashlib.sha256(v.tobytes()).hexdigest() for v in folds]==meta['partition']['fold_sha']
    ctrl,hashes=maps(len(T),T.device)
    audit=pixels(j,x,b,T,ctrl)
    print(j,'pixel audit',audit,flush=True)
    a,w,kd=estimate(j,x,b,T,folds,gl,y,ctrl)
    rows=z['stats']
    base=rows[:,1:,1,1:50]
    assert base.shape==a[:,0].shape
    whole=base[:,:,ctrl['whole'][:,0].cpu().numpy()]
    vals=dict(q=rows[:,1:,1,50].mean(1),fp=rows[:,1:,0,0].mean(1))
    for k,v in dict(orig=base,whole=whole,halves=a[:,0],words=a[:,1]).items():
        vals[k]=held(v)
        vals['uniform_'+k]=v.mean((1,2))
        r=np.arange(len(y))
        vals['same_'+k]=.5*sum(v[r,i,v[:,i,:,0].argmax(1)] for i in (0,1))
    assert np.allclose(vals['uniform_orig'],vals['uniform_whole'])
    fp=rows[:,0,0,0,0]<50
    p=rows[:,0,1,50,0]<50
    groups=dict(full=np.ones(len(y),bool),both_low=fp&p,only_fp_low=fp&~p,only_q_low=~fp&p)
    results={k:report(vals,mask,y) for k,mask in groups.items()}
    print(j,'mAP',{k:round(v[0],4) for k,v in results['full']['means'].items()},flush=True)
    save('patch_word_groups',j,dict(inputs=sha,cache=meta['cache'],device=t.cuda.get_device_name(),
        seed=42,torch=str(t.__version__),workers=8,code=checksum(Path(__file__)),
        fold=meta['partition'],shuffle_sha=hashes,report=results,kd_samples=kd,pixels=audit,
        mass_quantiles_halves_words=np.quantile(w,[0,.25,.5,.75,1],axis=(0,2)).tolist(),
        metrics=['AP','P','miss200','first_rank','hits200'],
        same='select on evaluation fold with labels',uniform='expectation over all 49',
        held='select on A with labels, evaluate on B and reverse',whole='exact column reindex, ties can change',
        seconds=time.monotonic()-start,peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    with t.inference_mode():
        for j in '12':run(j)
    print('DONE',flush=True)
