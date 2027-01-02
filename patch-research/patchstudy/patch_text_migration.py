"""Post-hoc source of the gain from changing membership at fixed patch order."""
from patch_text_support import (Path,time,json,t,np,load_inputs,post,checksum,measure,init,save,
        bootstrap,pixels,shapley,replay,check_transform,blocks,get,rank)

# 0..15: enter from ranks 33..512, enter from >512, exit, remainder.
# 16,17: matched transfer of the positive increments to a random patch or random IDs.

def controls(q,random,mask,order,delta,noise):
    # Keep the winning patch's multiset of increments within each original rank stratum.
    # Nominate the equally many highest-ranked IDs by the control, assign by Q rank.
    n=len(q)
    count=mask.sum(1)
    col=t.arange(31,device=q.device)
    keep=col[None,:]<count[:,None]
    ix=t.where(mask,order,order.shape[1]).topk(31,dim=1,largest=False,sorted=True).indices
    d=delta.gather(1,ix)*keep
    def assign(z):
        ids=z.topk(31,dim=1).indices
        o=order.gather(1,ids).masked_fill(~keep,order.shape[1]).argsort(1)
        ids=ids.gather(1,o)
        return t.zeros_like(q).scatter_(1,ids,d)
    return assign(random),assign(noise)


def changes(q,w,rng_word,generator):
    m,b,_=blocks(q,w)
    chosen=get(m,b,1)
    rank_q=rank(b[0][0])
    rank_chosen=rank(b[1][0])
    cur=(rank_q<32)
    new=(rank_chosen<32)
    diff=chosen-q
    incoming=new&~cur
    leaving=cur&~new
    assert (diff[incoming]>=0).all() and (diff[leaving]<=0).all()
    low=(rank_q>=32)&(rank_q<512)
    high=rank_q>=512
    c1=incoming&low
    c2=incoming&high
    rest=~(incoming|leaving)
    pieces=[diff*c for c in [c1,c2,leaving,rest]]
    text=t.rand(q.shape,device=q.device,dtype=t.float64,generator=generator)
    controls_by_band=[]
    for area,eligible in [(c1,low),(c2,high)]:
        controls_by_band.append(controls(q,rng_word.masked_fill(~eligible,-t.inf),area,rank_q,diff,
                                         text.masked_fill(~eligible,-t.inf)))
    base=q+pieces[2]+pieces[3]
    ctrl=[base+i+k for i,k in zip(*controls_by_band)]
    meta=t.stack([diff.masked_fill(~c,0.).sum(1) for c in [c1,c2,leaving,rest]],1)
    assert max(float(abs(v.sum(1)-1.).max()) for v in ctrl)<1.e-10
    assert float(abs(sum(pieces)+q-chosen).max())<1.e-12
    return pieces,ctrl,meta


def one(j,A,B,idx,x,q,p,T,gl,y):
    ids=A[:,1,1:50,0].argmax(1)+1
    row=np.arange(len(ids))
    w=x[row,ids]
    random_id=np.random.default_rng(42).integers(1,50,size=len(y))
    other=x[row,random_id]
    G=p[idx]
    L=t.tensor(gl[idx],device=q.device)
    Y=t.tensor(y,device=q.device)
    generator=t.Generator(device=q.device).manual_seed(42)
    samples=[]
    outputs=[]
    meta=[]
    for i in range(0,len(y),256):
        sl=slice(i,i+256)
        z=post(q[sl],T)
        v=post(w[sl],T)
        deltas,ctrl,mass=changes(z,v,other[sl].double()@T.T,generator)
        meta.append(mass)
        vals=[]
        for k in range(18):
            d=ctrl[k-16] if k>=16 else z+sum(deltas[b] for b in range(4) if k&(1<<b))
            # The three groups (and the two bands of entrants) are disjoint.
            assert d.min()>=0
            s=(d/d.sum(1,keepdim=True))@G.T
            a,o=measure(j,s,L,Y[sl])
            vals.append(a)
            if i%1536==0:
                u=o[:6]
                rank_out=t.empty_like(u,dtype=t.float32)
                rank_out.scatter_(1,u,t.arange(1,len(idx)+1,device=q.device,dtype=t.float32).expand_as(u))
                samples.append(((1-rank_out/(len(idx)+1)).cpu(),Y[sl][:6].cpu(),a[:6,:2].cpu()))
        outputs.append(t.stack(vals,1))
    M=t.cat(outputs).cpu().numpy()
    error=abs(M[:,0]-B[:,1,50]).max()
    assert error<.001,error
    return M,t.cat(meta).cpu().numpy(),dict(kd=replay(samples,L,j),q_error=float(error),
        transform_error=check_transform(T,w,q,p))


def report(a,p,y,mask):
    z=a[mask]
    cl=y[mask]
    ci=bootstrap(cl)
    phi=shapley(z[:,[0,3,4,7,8,11,12,15]])
    # Split entrants' group credit while keeping the exact three-group Shapley totals.
    near=np.zeros_like(z[:,0])
    for k,weight in [(0,1/3),(4,1/6),(8,1/6),(12,1/3)]:
        near+=weight*(z[:,k+1]-z[:,k]+z[:,k+3]-z[:,k+2])/2.
    split=np.stack([near,phi[:,0]-near],1)
    def diff(i,k):return ci(z[:,i,0]-z[:,k,0])
    return dict(n=len(cl),classes=len(np.unique(cl)),metrics=z.mean(0).tolist(),
        change=diff(15,0),only_in=diff(3,0),only_exit=diff(4,0),only_rest=diff(8,0),
        no_in=diff(12,0),without_far=diff(13,0),without_near=diff(14,0),
        vs_patch=diff(15,16),vs_shuffle=diff(15,17),
        mass_pct=[ci(v*100) for v in p[mask].T],
        band_credit={k:ci(split[:,i,0]) for i,k in enumerate(['from_33_to_512','beyond_512'])},
        shapley={key:[ci(d) for d in phi[:,k].T] for k,key in enumerate(['incoming','outgoing','rest'])})


def run(j):
    start=time.monotonic()
    x,h,q,b,T,pi,files,gl,y,sha,prev=load_inputs(j)
    path=Path('oracle_text_rows_'+j+'.npz')
    src=Path('oracle_text_report_'+j+'.json')
    assert checksum(src) in Path('oracle_text_report.log').read_text()
    old=json.loads(src.read_text())
    assert old['cache_sha']==checksum(path) and sha==old['inputs']
    log=dict(source=checksum(src),cache=old['cache_sha'])
    ref=Path('patch_text_support_'+j+'.json')
    log['prior']=checksum(ref)
    assert log['prior'] in Path('patch_text_support.log').read_text()
    other=json.loads(ref.read_text())['diagnostic_only']
    z=np.load(path)
    assert np.array_equal(z['y'],y)
    stats=z['stats']
    p=post(b,T)
    a=[]
    for i,idx in enumerate([z['B'],z['A']]):
        m,g,ck=one(j,stats[:,1+i],stats[:,2-i],idx,x,q,p,T,gl,y)
        print(j,i,'means',m[:,:,0].mean(0),'checks',ck,flush=True)
        a.append((m,g,ck))
    m,g=[.5*(u+v) for u,v in zip(a[0][:2],a[1][:2])]
    fp=stats[:,0,0,0,0]<50
    base=stats[:,0,1,50,0]<50
    groups={k:report(m,g,y,mask) for k,mask in [('all',y>=0),('both_under50',fp&base),
         ('fp_only_under50',fp&~base),('p376_only_under50',~fp&base),('both_at_least50',~fp&~base)]}
    for key,r in groups.items():
        target=other[key]['metrics']
        for i,k in [(0,0),(15,1)]:
            assert abs(np.subtract(target[k],r['metrics'][i])).max()<.001
        print(j,key,'credit by band',np.round([u[0] for u in r['band_credit'].values()],3),'shapley',
              [round(item[0][0],3) for item in r['shapley'].values()],flush=True)
    check=pixels(j,x,h,q,b,T)
    save('patch_text_migration',j,dict(inputs=sha,reference=log,diagnostic_only=groups,
         paired_folds=[row[-1] for row in a],pixel=check,seed=42,bootstrap_by_class=10000,
         workers=8,device=t.cuda.get_device_name(),seconds=time.monotonic()-start,
         peak=t.cuda.max_memory_allocated(),bits=['1 rank 33-512','2 rank 513+','4 exit','8 rest','16 random patch','17 shuffled IDs'],
         columns=old['columns']))


if __name__=='__main__':
    init()
    with t.inference_mode():
        for j in '12':run(j)
    print('DONE')
