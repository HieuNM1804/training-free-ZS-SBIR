"""Which part of the rank change improves text retrieval? Label-assisted audit only."""
from patch_text_factor import (Path,time,json,t,np,load_inputs,post,checksum,measure,init,save,
        bootstrap,pixels,factorial,shapley,replay,check_transform)


def rank(ids):
    pos=t.arange(ids.shape[1],device=ids.device).expand_as(ids)
    return t.empty_like(ids).scatter_(1,ids,pos)


def blocks(q,w):
    mass,_,orders=factorial(q,w)
    a,b=orders[0],orders[2]
    ra,rb=rank(a),rank(b)
    assert t.equal(a[:,0],b[:,0])
    def partition(o,r):
        # Rank zero stays at zero. Only the middle and lower blocks can move.
        where=r.gather(1,o)<32
        order=where.byte().argsort(dim=1,descending=True,stable=True)
        z=o.gather(1,order)
        assert (r.gather(1,z[:,:32])<32).all()
        return z
    # bank[membership][ordering] is the concatenation of two independently sorted sets.
    bank=[[a,partition(b,ra)],[partition(a,rb),b]]
    prior=ra.gather(1,b[:,1:32])+1
    meta=t.stack([(prior>32).sum(1),((prior>32)&(prior<=512)).sum(1),(prior>512).sum(1),
                  prior.double().median(1).values,prior[:,0]],1)
    return mass,bank,meta


def get(mass,bank,i):
    middle=bank[i&1][(i>>1)&1][:,:32]
    lower=bank[i&1][(i>>2)&1][:,32:]
    ids=t.cat([middle,lower],1)
    assert t.equal(ids[:,0],bank[0][0][:,0])
    return t.zeros_like(mass).scatter_(1,ids,mass)


def one(j,A,B,idx,x,q,p,T,gl,y):
    r=np.arange(len(y))
    ids=A[:,1,1:50,0].argmax(1)+1
    w=x[r,ids]
    G=p[idx]
    L=t.tensor(gl[idx],device=q.device)
    Y=t.tensor(y,device=q.device)
    audit=[]
    batches=[]
    metas=[]
    for i in range(0,len(y),256):
        sl=slice(i,i+256)
        z=post(q[sl],T)
        v=post(w[sl],T)
        m,bank,meta=blocks(z,v)
        metas.append(meta)
        assert t.equal(get(m,bank,0),z)
        vals=[]
        for k in range(8):
            new=get(m,bank,k)
            if not i:
                assert (new.sort(dim=1,descending=True).values==m).all()
                assert t.equal(new[:1],get(*blocks(z[:1],v[:1])[:2],k))
            a,o=measure(j,new@G.T,L,Y[sl])
            vals.append(a)
            if i%1024==0:
                u=o[:8]
                rank=t.empty_like(u,dtype=t.float32)
                rank.scatter_(1,u,t.arange(1,len(idx)+1,device=q.device,dtype=t.float32).expand_as(u))
                audit.append(((1-rank/(len(idx)+1)).cpu(),Y[sl][:8].cpu(),a[:8,:2].cpu()))
        batches.append(t.stack(vals,1))
    M=t.cat(batches).cpu().numpy()
    err=float(abs(M[:,0]-B[:,1,50]).max())
    assert err<.001,err
    return M,t.cat(metas).cpu().numpy(),dict(kd=replay(audit,L,j),q_error=err,
            order_first_row_identical=True,transform_error=check_transform(T,w,q,p))


def report(a,p,y,mask):
    z=a[mask]
    cl=y[mask]
    ci=bootstrap(cl)
    phi=shapley(z)
    diff=lambda i,k:ci(z[:,i,0]-z[:,k,0])
    return dict(n=len(cl),classes=len(np.unique(cl)),metrics=z.mean(0).tolist(),
        order_gain=diff(7,0),membership=diff(1,0),within=diff(2,0),outside=diff(4,0),
        both_orders=diff(6,0),new_set_and_within=diff(3,0),new_set_and_outside=diff(5,0),
        interaction_ab=ci(z[:,3,0]+z[:,0,0]-z[:,1,0]-z[:,2,0]),
        location={k:ci(d) for k,d in zip(['from_outside','from_33_to_512','beyond_512',
            'mean_of_median_ranks','rank_of_new_second'],p[mask].T)},
        shapley={key:[ci(d) for d in phi[:,k].T] for k,key in enumerate(['members','inside','outside'])})


def run(j):
    start=time.monotonic()
    x,h,q,b,T,pi,files,gl,y,sha,prev=load_inputs(j)
    path=Path('oracle_text_rows_'+j+'.npz')
    src=Path('oracle_text_report_'+j+'.json')
    assert checksum(src) in Path('oracle_text_report.log').read_text()
    old=json.loads(src.read_text())
    assert old['cache_sha']==checksum(path) and sha==old['inputs']
    log=dict(source=checksum(src),cache=old['cache_sha'])
    ref=Path('patch_text_factor_'+j+'.json')
    log['prior']=checksum(ref)
    assert log['prior'] in Path('patch_text_factor.log').read_text()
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
        for i,k in [(0,0),(7,2)]:
            assert abs(np.subtract(target[k],r['metrics'][i])).max()<.001
        print(j,key,'membership',np.round(r['membership'],3),'shapley',
              [round(item[0][0],3) for item in r['shapley'].values()],flush=True)
    check=pixels(j,x,h,q,b,T)
    save('patch_text_support',j,dict(inputs=sha,reference=log,diagnostic_only=groups,
         paired_folds=[row[-1] for row in a],pixel=check,seed=42,bootstrap_by_class=10000,
         workers=8,device=t.cuda.get_device_name(),seconds=time.monotonic()-start,
         peak=t.cuda.max_memory_allocated(),bits=['1 members','2 within','4 outside'],
         columns=old['columns']))


if __name__=='__main__':
    init()
    with t.inference_mode():
        for j in '12':run(j)
    print('DONE')
