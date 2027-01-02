"""Select a sketch position with one set of words. Transfer across words AND photos."""
from oracle_text_scores import (Path,time,json,hashlib,t,np,load_inputs,post,checksum,measure,init,save)
from oracle_text_report import bootstrap,pixels
from patch_text_factor import replay
from without_fp31 import Readouts,load,Images,paths
from ce_readouts import encode


def estimate(j,x,h,q,b,T,halves,gl,y):
    ids=np.array_split(np.random.default_rng(42).permutation(len(T)),2)
    assert not set(ids[0]).intersection(ids[1]) and len(set(np.concatenate(ids)))==len(T)
    sets=[T[i].contiguous() for i in ids]
    phys=[t.tensor(v,device=x.device) for v in halves]
    labels=[t.tensor(gl[v],device=x.device) for v in halves]
    Y=t.tensor(y,device=x.device)
    audit={}
    for u,V in enumerate(sets):
        audit[u]=pixelcheck(j,x,q,b,V)
    P=[post(b,v) for v in sets]
    out=[]
    samples=[[[],[]],[[],[]]]
    start=time.monotonic()
    for i in range(0,len(y),64):
        sl=slice(i,i+64)
        z=t.cat([x[sl],q[sl,None]],1).flatten(0,1)
        ys=Y[sl].repeat_interleave(51)
        parts=[]
        for w,V in enumerate(sets):
            s=post(z,V)@P[w].T
            both=[]
            for f,idx in enumerate(phys):
                a,o=measure(j,s.index_select(1,idx),labels[f],ys)
                both.append(a.view(-1,51,5))
                if not i%1024:
                    r=o[:51]
                    rr=t.empty_like(r,dtype=t.float32)
                    rr.scatter_(1,r,t.arange(1,len(idx)+1,device=x.device,dtype=t.float32).expand_as(r))
                    samples[w][f].append(((1-rr/(len(idx)+1)).cpu(),ys[:51].cpu(),a[:51,:2].cpu()))
            parts.append(t.stack(both,1))
        out.append(t.stack(parts,1))
        if not i%4096 or i+64>=len(y):
            t.cuda.synchronize()
            print(j,min(i+64,len(y)),round(time.monotonic()-start,1),flush=True)
    a=t.cat(out).cpu().numpy()
    assert a.shape==(len(y),2,2,51,5) and np.isfinite(a).all()
    kd=[[replay(sample,L,j) for sample,L in zip(pair,labels)] for pair in samples]
    return a,dict(kd=kd,pixels=audit,sizes=list(map(len,ids)),
            ids_sha=[hashlib.sha256(z.astype('<i8').tobytes()).hexdigest() for z in ids])


def pixelcheck(j,x,q,b,T):
    _,g,_,qs,_=paths('sketchy_'+j)
    m=Readouts(load())
    def raw(ds,ix):
        z=Images([ds[i] for i in ix])
        return t.stack([z[i] for i in range(len(ix))]).cuda()
    def read(a):
        return encode(m.v,(a.permute(0,3,1,2).contiguous().float()/255-m.mu)/m.sd)
    def calc(i,k):
        z=raw(qs,i)
        f,Q,_,_=read(z)
        _,v=m.read(m.stem(z))
        u=t.cat([f[:,None],m.message(v),Q[:,None]],1)
        _,_,B,_=read(raw(g,k))
        return post(u,T)@post(B,T).T
    n=8
    iq=np.linspace(0,len(x)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    ref=post(t.cat([x[iq],q[iq,None]],1),T)@post(b,T).T
    high=ref.amax(1).argmax(1).tolist()
    a=t.stack([calc([i],[k])[0,:,0] for i,k in zip(iq,ig)])
    z=calc(iq,ig)
    u=calc(iq[::-1]+iq[:2],high+ig+ig[::-1])
    d=calc(iq,high+ig)
    e=calc(iq[::-1]+iq,ig)
    err=max(float(s.abs().max()) for s in [a-z.diagonal(dim1=0,dim2=2).T,
          z-ref[:,:,ig],z-u[:n,:,n:2*n].flip(0),z-u[:n,:,2*n:].flip([0,2]),
          z[:2]-u[n:,:,n:2*n],z-d[:,:,n:],d-ref[:,:,high+ig],z-e[n:],z-e[:n].flip(0)])
    assert err<2.e-4
    return dict(max_abs=err,tol=2.e-4,n=n,higher=int((ref.amax((1,2))>ref[:,:,ig].diagonal(dim1=0,dim2=2).amax(0)).sum()))


def evaluate(a,o):
    n=len(a)
    r=np.arange(n)
    ix=np.random.default_rng(42).integers(1,49,size=n)
    records=[]
    for w in [0,1]:
        for f in [0,1]:
            x=a[:,w,f,1:50,0].argmax(1)+1
            y=a[:,1-w,f,1:50,0].argmax(1)+1
            v=o[:,1+f,0,1:50,0].argmax(1)+1
            full=o[:,1+f,1,1:50,0].argmax(1)+1
            shuffle=(x-1+ix)%49+1
            B=a[:,1-w,1-f]
            C=o[:,2-f,1]
            records.append(dict(q=B[:,50],fp_words=B[:,0],same=B[r,y],cross=B[r,x],visual=B[r,v],
                shuffled=B[r,shuffle],q_all=C[:,50],cross_all=C[r,x],best_all=C[r,full],
                random=B[:,1:50].mean(1),same_id_pct=(x==y)*100.))
    return {k:np.mean([d[k] for d in records],axis=0) for k in records[0]}


def report(a,y,mask):
    sub={k:v[mask] for k,v in a.items()}
    cl=y[mask]
    ci=bootstrap(cl)
    ids=sub.pop('same_id_pct')
    diff=lambda x,z:ci(sub[x][:,0]-sub[z][:,0])
    return dict(n=len(cl),classes=len(np.unique(cl)),metrics={k:v.mean(0).tolist() for k,v in sub.items()},
        same_id_pct=ci(ids),cross_vs={k:diff('cross',k) for k in ('q','same','visual','shuffled','random')},
        all_vs_q=diff('cross_all','q_all'),all_vs_best=diff('cross_all','best_all'))


def run(j):
    start=time.monotonic()
    x,h,q,b,T,pi,files,gl,y,sha,prev=load_inputs(j)
    path=Path('oracle_text_rows_'+j+'.npz')
    src=Path('oracle_text_report_'+j+'.json')
    assert checksum(src) in Path('oracle_text_report.log').read_text()
    old=json.loads(src.read_text())
    assert old['cache_sha']==checksum(path) and sha==old['inputs']
    z=np.load(path)
    assert np.array_equal(z['y'],y)
    stats=z['stats']
    raw,checks=estimate(j,x,h,q,b,T,[z['A'],z['B']],gl,y)
    a=evaluate(raw,stats)
    fp=stats[:,0,0,0,0]<50
    base=stats[:,0,1,50,0]<50
    groups={k:report(a,y,mask) for k,mask in [('all',y>=0),('both_under50',fp&base),
         ('fp_only_under50',fp&~base),('p376_only_under50',~fp&base),('both_at_least50',~fp&~base)]}
    for key,r in groups.items():
        if key in old['report']['held_out']:
            target=old['report']['held_out'][key]['metrics']
            for tag,reference in [('q_all','p376'),('best_all','text_best')]:
                assert abs(np.subtract(target[reference],r['metrics'][tag])).max()<.001
        print(j,key,'vs_q',np.round(r['cross_vs']['q'],3),'vs_same',np.round(r['cross_vs']['same'],3),
            'all_vs_q',np.round(r['all_vs_q'],3),flush=True)
    save('patch_vocabulary_halves',j,dict(inputs=sha,prior=checksum(src),cache=old['cache_sha'],
         diagnostic_only=groups,checks=checks,seed=42,bootstrap_by_class=10000,workers=8,
         device=t.cuda.get_device_name(),seconds=time.monotonic()-start,peak=t.cuda.max_memory_allocated(),
         columns=old['columns']))


if __name__=='__main__':
    init()
    with t.inference_mode():
        for j in '12':run(j)
    print('DONE')
