"""Diagnostic only. Probe every location with the same frozen FP readout and photo."""
from pathlib import Path
import hashlib,time
from direct_core import features,labels,t,np,interval
from fp_reflect_encode import paths,Images,tokens,data
from shared_rival_limit import reference,score_selections
from stable_terms import partition
from pair_language import shots,grade,earlier,record,main
from tf_sbir import metrics

STAGES=[str(i) for i in range(11)]+['att11','11']


def probe(m,rgb):
    x=m.begin(rgb)
    def read(x):
        return m.message(m.read(x)[1])
    out=[read(x)]
    for i in range(10):
        x=m.L[i](x)
        out.append(read(x))
    b=m.L[10]
    u=x+b.attention(b.ln_1(x))
    out.append(read(u))
    x=u+b.mlp(b.ln_2(u))
    out.append(read(x))
    return t.stack(out,1)


def checks(m,q,g,h):
    def raw(ds,ix):
        a=Images([ds[k] for k in ix])
        return t.stack([a[i] for i in range(len(ix))]).cuda()
    def calc(a,b):
        return probe(m,raw(q,a)).flatten(1,2)@tokens(m,raw(g,b))[:,0].T
    n=8
    iq=np.linspace(0,len(q)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    ref=probe(m,raw(q,iq)).flatten(1,2)@h.T
    high=ref.amax(1).argmax(1).tolist()
    a=t.stack([calc([i],[k])[0,:,0] for i,k in zip(iq,ig)])
    b=calc(iq,ig)
    c=calc(iq[::-1]+iq[:3],high+ig[::-1]+ig)
    d=calc(iq,high+ig)
    e=calc(iq[::-1]+iq,ig)
    diffs=[a-b.diagonal(dim1=0,dim2=2).T,b-ref[:,:,ig],b-c[:n,:,n:2*n].flip([0,2]),
        b-c[:n,:,2*n:].flip(0),b[:3]-c[n:,:,2*n:],b-d[:,:,n:],d-ref[:,:,high+ig],
        b-e[n:],b-e[:n].flip(0)]
    err=t.stack([z.abs().reshape(len(z),len(STAGES),49,-1).amax((0,2,3)) for z in diffs]).amax(0)
    assert float(err.max())<2.e-4
    return dict(max_abs=err.tolist(),tol=2.e-4,pairs=n,
                higher=int((ref.amax((1,2))>ref[:,:,ig].diagonal(dim1=0,dim2=2).amax(0)).sum()))


def stats(j,Z,H,L,Y,audit):
    n=len(H)
    rng=t.arange(1,n+1,device=H.device,dtype=t.float64)
    vals=[]
    # Bound temporary storage, flatten only the local positions for scoring.
    X=Z.flatten(0,2)
    y=Y.repeat_interleave(len(STAGES)*49)
    for i in range(0,len(X),3072):
        scores=X[i:i+3072]@H.T
        order=scores.argsort(dim=1,descending=True,stable=True)
        hit=L[order]==y[i:i+len(scores),None]
        c=hit.cumsum(1,dtype=t.int32)
        auc=((~hit)*c).sum(1).double()/((n-c[:,-1])*c[:,-1])
        p=100 if j=='1' else 200
        cut=n if j=='1' else 200
        ap=100*(hit[:,:cut]*c[:,:cut]/rng[:cut]).sum(1)/c[:,cut-1].clamp_min(1)
        prec=c[:,p-1].double()*(100/p)
        first=(~(c.bool())).sum(1)+1
        vals.append(t.stack([auc,ap,prec,(c[:,199]==0)*100,first,c[:,199]],1))
        if i==0 and audit is not None:
            k=t.arange(len(STAGES),device=Z.device)*49
            r=t.empty_like(order[k],dtype=t.float32)
            r.scatter_(1,order[k],rng.float().expand_as(r))
            for a in k.tolist():
                pos=t.where(hit[a])[0]
                neg=t.where(~hit[a])[0]
                assert abs(float((pos[:,None]<neg[None]).double().mean()-auc[a]))<1.e-12
            audit.append(((1-r/(n+1)).cpu(),y[k].cpu(),vals[-1][k,1:3].cpu()))
    return t.cat(vals).view(len(Y),len(STAGES),49,6)


def validate(j,samples,L):
    rank,y,v=[t.cat(x) for x in zip(*samples)]
    it=metrics.metric_batches(zip(rank,y),L.cpu(),0 if j=='1' else 200,100 if j=='1' else 200,8)
    err=float(abs(100*t.cat(list(it)).double()-v).max())
    assert err<.001
    return dict(n=len(y),err=err)


def curve(A,B,idx):
    # A and B contain label-derived diagnostics only. The scores were fixed first.
    best=A[:,:,:,0].argmax(2)
    k=np.arange(len(A))
    row=np.arange(len(STAGES))
    u=k[:,None]
    same=B[u,row,best,1:]
    base=B[:,-1,:,1:]
    final=base[u,best]
    reverse=B[u,row,best[:,[-1]],1:]
    shuffled=base[u,best[idx]]
    uniform=base.mean(1)[:,None]
    same_id=100.*(best==best[:,[-1]])
    return dict(at_depth=same,transfer=final,reverse=reverse,shuffled=shuffled,
                uniform=uniform,agreement=same_id)


def report(a,y,mask):
    out={}
    cl=y[mask]
    m={k:v[mask] for k,v in a.items()}
    for i,s in enumerate(STAGES):
        z=m['transfer'][:,i]
        last=m['transfer'][:,-1]
        out[s]=dict(at_depth=m['at_depth'][:,i].mean(0).tolist(),
                    transfer=z.mean(0).tolist(),reverse_ap=float(m['reverse'][:,i,0].mean()),
                    shuffled_ap=float(m['shuffled'][:,i,0].mean()),
                    same_id_pct=float(m['agreement'][:,i].mean()),
                    vs_shuffle=interval(z[:,0]-m['shuffled'][:,i,0],cl),
                    vs_last=interval(z[:,0]-last[:,0],cl))
    return dict(n=len(cl),classes=len(np.unique(cl)),uniform=m['uniform'][:,0].mean(0).tolist(),depth=out)


def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    old=earlier(j,sha,'patch_objective' if j=='1' else 'patch_objective_replay')
    T=T.double()
    s=reference(f,Q,None,h,B,T)
    ck=shots(j,m,reference,s,T)
    names,L,Y,pi=labels(j)
    rows,ranks,full,maps,_,_=grade(j,s)
    for k in full:assert abs(np.subtract(full[k],old['metrics'][k])).max()<1.e-6
    _,files,gl,qs,_=paths('sketchy_'+j)
    ck['patch']=checks(m,qs,files,h)
    folds,info=partition(j,files,gl.numpy(),pi)
    assert info==old['partition']
    lab=gl.cuda()
    gallery=[(h[g],lab[g]) for g in folds]
    audit=[[],[]]
    cubes=[[],[]]
    digest=hashlib.sha256()
    err=t.zeros((),device=h.device)
    n=0
    for raw in data.threaded_batches(Images(qs),96,10,True):
        digest.update(raw.numpy())
        z=probe(m,raw.cuda(non_blocking=True))
        e=n+len(raw)
        err=t.maximum(err,(z[:,-1]-V[n:e,1:].cuda(non_blocking=True)).abs().amax())
        for i,(H,labels_i) in enumerate(gallery):
            out=stats(j,z,H,labels_i,Y[n:e],audit[i] if n%1920==0 else None)
            cubes[i].append(out)
        n=e
        if n%1920==0 or n==len(qs):print(j,n,round(time.monotonic()-start,2),float(err),flush=True)
    assert digest.hexdigest() in Path('ce_tokens.log').read_text() and n==len(qs)
    assert float(err)<2.e-4
    ck.update(max_final=float(err),rgb=digest.hexdigest())
    arr=[t.cat(c).cpu().numpy() for c in cubes]
    assert all(np.isfinite(x).all() for x in arr)
    cache=Path('onset_diagnostics_'+j+'.npy')
    assert not cache.exists()
    np.save(cache,np.stack(arr))
    with cache.open('rb') as stream:trace=hashlib.file_digest(stream,'sha256').hexdigest()
    print(j,cache,trace,flush=True)
    idx=np.random.default_rng(42).permutation(n)
    curves=[]
    for i in range(2):
        curves.append(curve(arr[i],arr[1-i],idx))
    combined={k:.5*(curves[0][k]+curves[1][k]) for k in curves[0]}
    y=Y.cpu().numpy()
    fp=maps['fp'][:,0]<50
    p=maps['p376'][:,0]<50
    result={k:report(combined,y,mask) for k,mask in [('all',y>=0),('both_under50',fp&p),
                  ('only_fp_under50',fp&~p),('only_p376_under50',~fp&p)]}
    print(j,[(k,round(v['at_depth'][0],2),round(v['transfer'][0],2),round(v['shuffled_ap'],2))
          for k,v in result['all']['depth'].items()],flush=True)
    # Reproduce all held-out rankings for the endpoint positions and both baselines.
    held=[]
    fold_kd=[]
    for i,sub in enumerate(folds):
        other=folds[1-i]
        best=t.as_tensor(arr[i][:,-1,:,0].argmax(1),device=h.device)
        test=dict(fp=t.zeros_like(Y),p376=None,patch11=best+1)
        selected,kd=score_selections(j,V.cuda(),test,h[other],lab[other],Y,s['p376'][:,other])
        held.append(selected)
        fold_kd.append(dict(sample=validate(j,audit[i],lab[sub]),endpoint=kd))
    metrics={k:((held[0][k]+held[1][k])*.5).mean(0).tolist() for k in held[0]}
    for k in ('fp','p376'):
        assert abs(np.subtract(metrics[k],old['diagnostic_only']['all']['metrics'][k])).max()<1.e-6
    delta=abs(np.subtract(metrics['patch11'],result['all']['depth']['11']['transfer']))
    print(j,'replay difference',delta,flush=True)
    assert delta[0]<.005 and delta[1]<.005
    record('patch_onset',j,sha,ck,full,rows,ranks,L,Y,start,diagnostic_only=result,partition=info,
           fold_kd=fold_kd,fold_metrics=metrics,endpoint_delta=delta.tolist(),cache_digest=trace,
           loader_workers=10,bootstrap_by_class=10000)


if __name__=='__main__':main(run)
