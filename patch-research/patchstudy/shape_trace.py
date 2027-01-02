"""Diagnose spatial layout separately from identity on detached AP winners."""
from patch_transfer import *
from direct_ablation import earlier


def maps(z):
    # Same grid on both sides. Remove the self term.
    mask=~t.eye(49,device=z.device,dtype=t.bool)
    x=(z@z.mT)[:,mask].reshape(-1,49,48).double()
    return t.nn.functional.normalize(x-x.mean(-1,True),dim=2)


def rank(s,y):
    v=s.gather(2,y[:,None,None].expand(-1,s.size(1),1))
    higher=(s>v).sum(2)
    ties=(s==v).sum(2)
    assert ties.min()>=1
    hit=lambda k:100*((k-higher).clamp_min(0)/ties.double()).clamp_max(1)
    return t.stack([hit(1),hit(10),100*(1-(higher+(ties-1)*.5)/(s.size(2)-1))],2)


def inspect(x,h,z,loc,classes,wrong):
    perm=t.tensor(np.random.default_rng(42).permutation(48),device=x.device)
    out=[]
    for c in np.unique(classes):
        photo=np.flatnonzero(classes==c)
        sel=np.flatnonzero(classes[loc]==c)
        p=t.tensor(photo,device=x.device)
        idx=lambda u:t.tensor(np.searchsorted(photo,u),device=x.device)
        own=idx(loc[sel])
        other=idx(wrong[loc[sel]])
        assert np.all(photo[own.cpu().numpy()]==loc[sel]) and (other!=own).all()
        a=x[sel]
        stats=rank(a@h[p].T,own)
        u,v=maps(a[:,1:]),maps(z[p])
        obj=t.einsum('ijk,ljk->ijl',u,v)
        sham=t.einsum('ijk,ljk->ijl',u,v[:,:,perm])
        pick=lambda y:obj.gather(2,y[:,None,None].expand(-1,49,1))
        result=t.cat([stats[:,1:],rank(obj,own),rank(sham,own),pick(own),pick(other),pick(own)-pick(other)],2)
        out.append((sel,result,stats[:,0]))
    order=np.argsort(np.concatenate([r[0] for r in out]))
    return tuple(t.cat([r[k] for r in out])[order] for k in (1,2))


def evaluate(x,aps,stats,global_stats,loc,classes,c):
    a,b=[v[:,:,c] for v in aps]
    ix=t.arange(len(x),device=x.device)
    near=(x[:,1:]*x[:,:1]).sum(2).argmax(1)
    def once(u,v):
        mask=(u[:,1:]>=u[:,1:].amax(1,True)-1.e-8).double()
        w=mask/mask.sum(1,True)
        return (w[:,:,None]*stats).sum(1),(w*v[:,1:]).sum(1)
    P,A=once(a,b)
    R,D=once(b,a)
    win=(P+R)/2
    key=['r1','r10','auc','geom1','geom10','geom_auc','sham1','sham10','sham_auc','source','other','gap']
    data=dict(ap=(A+D)/2,near_ap=((a+b)/2)[ix,near+1],fp_ap=(a[:,0]+b[:,0])/2)
    for j,k in enumerate(key):
        data['win_'+k]=win[:,j]
        data['near_'+k]=stats[ix,near,j]
        data['diff_'+k]=win[:,j]-stats[ix,near,j]
        if j<3:
            data['fp_'+k]=global_stats[:,j]
            data['win_minus_fp_'+k]=win[:,j]-global_stats[:,j]
    data['gap_vs_sham']=data['win_geom_auc']-data['win_sham_auc']
    out={}
    vals=t.stack(list(data.values()),1).cpu().numpy()
    baseline=(a[:,0]+b[:,0]).cpu().numpy()/2
    for k,mask in [('all',np.ones(len(loc),bool)),('fp_under50',baseline<50)]:
        sums=np.zeros((len(classes),vals.shape[1]))
        np.add.at(sums,loc[mask],vals[mask])
        count=np.bincount(loc[mask],minlength=len(classes))
        use=count>0
        metrics={name:interval(v,classes[use]) for name,v in zip(data,(sums[use]/count[use,None]).T)}
        out[k]=dict(n_source=int(use.sum()),n_query=int(mask.sum()),values=metrics)
    return out


@t.inference_mode()
def run(j):
    start=time.monotonic()
    q,g,sha,_=load_bank(j)
    old=earlier(j,sha,'patch_transfer')
    _,files,gl,qs,y=paths('sketchy_'+j)
    _,L,Y,pi=labels(j)
    gl=gl.numpy()
    src,loc,wrong,alt=sources(files,qs,gl,y.numpy())
    folds,info=partition(j,files,gl,pi)
    assert info==old['partition']
    ix=t.tensor(src,device=pi.device)
    x=t.cat([q[0][:,None],q[1]],1)
    h=g[0]
    z=g[1][ix]
    del q,g
    print(j,'input',x.size(),flush=True)
    stats,global_stats=inspect(x,h[ix],z,loc,gl[src],wrong)
    aps=[]
    kd=[]
    for i,subset in enumerate(folds):
        a,k=audit(x,h[subset],t.tensor(gl,device=pi.device)[subset],Y)
        print(j,'fold',i,k,flush=True)
        aps.append(a)
        kd.append(k)
    out={}
    for c,tag in enumerate(['all','200']):
        out[tag]=evaluate(x,aps,stats,global_stats,loc,gl[src],c)
        vals=out[tag]['all']['values']
        base=old['diagnostic_only'][tag]['all']['sketch']
        for k,b in [('ap','same_patch'),('near_ap','near'),('fp_ap','fp')]:
            assert abs(vals[k][0]-base[b][0])<1.e-5,(k,b,vals[k],base[b])
        print(j,tag,{k:v for k,v in vals.items() if k in ('diff_auc','diff_gap','diff_geom_auc')},flush=True)
    save('shape_trace',j,dict(inputs=sha,diagnostic_only=out,partition=info,kd_audit=kd,seed=42,
        bootstrap_by_class=10000,seconds=time.monotonic()-start,workers=10,
        device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
