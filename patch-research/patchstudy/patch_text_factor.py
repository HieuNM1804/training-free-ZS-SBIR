"""Post-hoc attribution for the same selected patch across all eight interventions."""
from oracle_text_scores import Path,time,json,t,np,load_inputs,post,checksum,measure,init,save
from oracle_text_report import bootstrap,pixels,metrics
from itertools import permutations

# bit 0 swaps the two top IDs, bit 1 changes the rest of the order,
# bit 2 changes the sorted probability vector. All eight are valid distributions.
def swap(ids,a,b):
    e=a[:,None]
    f=b[:,None]
    return t.where(ids==e,f,t.where(ids==f,e,ids))


def factorial(q,w):
    vq,oq=q.sort(dim=1,descending=True,stable=True)
    vw,ow=w.sort(dim=1,descending=True,stable=True)
    a,b=oq[:,0],ow[:,0]
    r=swap(ow,a,b)
    order=[oq,swap(oq,a,b),r,ow]
    assert t.equal(swap(r,a,b),ow) and t.equal(r[:,0],a)
    return vq,vw,order


def dist(u,v,order,i):
    return t.zeros_like(u).scatter_(1,order[i%4],v if i&4 else u)


def shapley(M):
    # Six replacement paths. Decompose each of the five metrics per sketch.
    out=np.zeros_like(M[:,:3])
    for p in permutations(range(3)):
        k=0
        for a in p:
            h=k|(1<<a)
            out[:,a]+=(M[:,h]-M[:,k])/6.
            k=h
    assert np.max(abs(out.sum(1)-M[:,7]+M[:,0]))<1.e-8
    return out


def replay(samples,L,j):
    rank,y,v=[t.cat(z) for z in zip(*samples)]
    it=metrics.metric_batches(zip(rank,y),L.cpu(),0 if j=='1' else 200,100 if j=='1' else 200,8)
    err=float(abs(100*t.cat(list(it)).double()-v).max())
    assert err<.001,err
    return dict(n=len(y),err=err)


def check_transform(T,w,q,p):
    def get(a,b):
        Q=post(q[a],T)
        W=post(w[a],T)
        basis=factorial(Q,W)
        return t.stack([dist(*basis,k)@p[b].T for k in range(8)],1)
    a=np.linspace(0,len(q)-1,7,dtype=int).tolist()
    b=np.linspace(0,len(p)-1,7,dtype=int).tolist()
    all_scores=get(a,list(range(len(p))))
    high=all_scores.argmax(2).flatten().tolist()
    k=len(high)
    z=get(a,b)
    u=get(a[::-1]+a[:2],high+b+b[::-1])
    single=t.stack([get([i],[h])[0,:,0] for i,h in zip(a,b)])
    e=[single-z.diagonal(dim1=0,dim2=2).T,z-all_scores[:,:,b],
       z-u[:7,:,k:k+7].flip(0),z-u[:7,:,k+7:].flip([0,2]),z[:2]-u[7:,:,k:k+7]]
    err=max(float(v.abs().max()) for v in e)
    assert err<1.e-10
    return err


def one(j,A,B,idx,x,q,p,T,gl,y,top):
    # A is used only for the post-hoc choice. Read the frozen patch on B only.
    r=np.arange(len(y))
    order=np.argsort(-A[:,1,1:50,0],axis=1,kind='stable')+1
    ids=order[:,0]
    w=x[r,ids]
    same=top[r,ids]==top[:,50]
    peer=top[:,1:50]==top[:,50,None]
    allowed=np.where(peer,A[:,1,1:50,0],-np.inf)
    same_best=allowed.argmax(1)+1
    any_same=peer.any(1)
    same_best[~any_same]=50
    top3=B[r[:,None],1,order[:,:3],0]
    group=np.stack([same,any_same,B[r,1,same_best,0],*top3.T],1)
    G=p[idx]
    L=t.tensor(gl[idx],device=q.device)
    Y=t.tensor(y,device=q.device)
    checks=[]
    parts=[]
    output_error=check_transform(T,w,q,p)
    for i in range(0,len(y),256):
        sl=slice(i,i+256)
        z=post(q[sl],T)
        v=post(w[sl],T)
        basis=factorial(z,v)
        assert t.equal(dist(*basis,0),z) and t.equal(dist(*basis,7),v)
        assert t.equal(basis[2][0][:,0],t.as_tensor(top[sl,50],device=q.device))
        vals=[]
        for k in range(8):
            pred=dist(*basis,k)@G.T
            a,order_k=measure(j,pred,L,Y[sl])
            vals.append(a)
            if i%1024==0:
                o=order_k[:8]
                rank=t.empty_like(o,dtype=t.float32)
                rank.scatter_(1,o,t.arange(1,len(idx)+1,device=q.device,dtype=t.float32).expand_as(o))
                checks.append(((1-rank/(len(idx)+1)).cpu(),Y[sl][:8].cpu(),a[:8,:2].cpu()))
        parts.append(t.stack(vals,1))
    M=t.cat(parts).cpu().numpy()
    err=[float(abs(M[:,0]-B[:,1,50]).max()),float(abs(M[:,7]-B[r,1,ids]).max())]
    assert max(err)<.001,err
    assert np.max(abs(M[same,6]-M[same,7]))<1.e-8
    kd=replay(checks,L,j)
    return M,group,dict(kd=kd,endpoint=err,transform_max=output_error)


def report(m,g,y,idx):
    v=m[idx]
    d=g[idx]
    cl=y[idx]
    ci=bootstrap(cl)
    phi=shapley(v)
    diff=lambda a,b:ci(v[:,a,0]-v[:,b,0])
    return dict(n=len(v),classes=len(np.unique(cl)),metrics=v.mean(0).tolist(),
        top3=d[:,3:].mean(0).tolist(),random_top3=ci(d[:,3:].mean(1)-v[:,0,0]),
        same_top_pct=ci(100*d[:,0]),any_same_top_pct=ci(100*d[:,1]),
        same_top_patch_or_q=ci(d[:,2]-v[:,0,0]),
        all_changes=diff(7,0),keep_q_top=diff(6,0),only_top=diff(1,0),
        only_order=diff(2,0),only_mass=diff(4,0),at_fixed_mass=diff(3,0),
        shapley={key:[ci(z) for z in phi[:,k].T] for k,key in enumerate(['first','rest','mass'])})


def run(j):
    start=time.monotonic()
    x,h,q,b,T,pi,files,gl,y,sha,prev=load_inputs(j)
    path=Path('oracle_text_rows_'+j+'.npz')
    src=Path('oracle_text_report_'+j+'.json')
    assert checksum(src) in Path('oracle_text_report.log').read_text()
    old=json.loads(src.read_text())
    assert old['cache_sha']==checksum(path) and sha==old['inputs']
    log=dict(source=checksum(src),cache=old['cache_sha'])
    z=np.load(path)
    assert np.array_equal(z['y'],y)
    stats,top=z['stats'],z['top']
    p=post(b,T)
    a=[]
    for i,idx in enumerate([z['B'],z['A']]):
        m,g,ck=one(j,stats[:,1+i],stats[:,2-i],idx,x,q,p,T,gl,y,top)
        print(j,i,'means',m[:,:,0].mean(0),'checks',ck,flush=True)
        a.append((m,g,ck))
    m,g=[.5*(u+v) for u,v in zip(a[0][:2],a[1][:2])]
    fp=stats[:,0,0,0,0]<50
    base=stats[:,0,1,50,0]<50
    groups={k:report(m,g,y,mask) for k,mask in [('all',y>=0),('both_under50',fp&base),
         ('fp_only_under50',fp&~base),('p376_only_under50',~fp&base),('both_at_least50',~fp&~base)]}
    for key,r in groups.items():
        if key in old['report']['held_out']:
            target=old['report']['held_out'][key]['metrics']
            for i,tag in [(0,'p376'),(7,'text_best')]:
                assert abs(np.subtract(target[tag],r['metrics'][i])).max()<.001
        print(j,key,'keep Q top',np.round(r['keep_q_top'],3),'shapley',
              [round(item[0][0],3) for item in r['shapley'].values()],flush=True)
    check=pixels(j,x,h,q,b,T)
    save('patch_text_factor',j,dict(inputs=sha,reference=log,diagnostic_only=groups,
         paired_folds=[row[-1] for row in a],pixel=check,seed=42,bootstrap_by_class=10000,
         workers=8,device=t.cuda.get_device_name(),seconds=time.monotonic()-start,
         peak=t.cuda.max_memory_allocated(),bits=['1 swap_first','2 rest_order','4 rank_mass'],
         columns=old['columns']))


if __name__=='__main__':
    init()
    with t.inference_mode():
        for j in '12':run(j)
    print('DONE')
