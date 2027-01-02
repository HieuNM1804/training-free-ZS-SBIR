"""Post-hoc selection between 50 locked scores. No selections are used for inference."""
from stable_terms import *
from pair_language import shots,grade,deltas,record,main
from direct_verify import replay
from routing_cutoff import audit


def reference(f,Q,v,h,B,T):
    p=post(B.double(),T)
    return dict(fp=f@h.T,p376=t.cat([post(x.double(),T)@p.T for x in Q.split(256)]))


def opponent(score,L,Y):
    # Count all wrong labels in the top 200. Break count ties by their first rank.
    y=Y[:,None]
    k=int(L.max())+1
    top=t.cat([v.argsort(dim=1,descending=True,stable=True)[:,:200].contiguous() for v in score.split(384)])
    order=L[top]
    n=t.zeros(len(y),k,device=L.device,dtype=t.long).scatter_add_(1,order,t.ones_like(order))
    z=n.gather(1,order).masked_fill(order==y,-1)
    c=z.amax(1)
    pick=order.gather(1,z.argmax(1,True))[:,0]
    choice=t.where(c<0,(Y+1)%k,pick)
    assert (choice!=Y).all()
    return choice,c>n.gather(1,y).flatten(),c>0


def wins(x,H,L,Y,opp,rnd):
    # AUC with the exact stable tie order used by KD for all score tables.
    sizes=t.bincount(L)
    counts=[]
    for i in range(0,len(Y),48):
        sl=slice(i,i+48)
        scores=x[sl].flatten(0,1)@H.T
        order=scores.argsort(dim=1,descending=True,stable=True)
        lab=L[order]
        y=Y[sl].repeat_interleave(50)
        num=(lab==y[:,None]).cumsum(1,dtype=t.int32)
        def area(w):
            v=w[sl].repeat_interleave(50)
            s=(num*(lab==v[:,None])).sum(1)
            if i==0:
                # Directly enumerate the ranks of positive and rival items for a sample.
                pairs=[(lab[k]==y[k]).nonzero().flatten() for k in range(3)]
                other=[(lab[k]==v[k]).nonzero().flatten() for k in range(3)]
                exact=t.stack([(a[:,None]<b[None]).sum() for a,b in zip(pairs,other)])
                assert t.equal(exact,s[:3])
            return 100.*s.double()/(sizes[y]*sizes[v])
        counts.append(t.stack([area(opp),area(rnd)],1).view(-1,50,2))
    return t.cat(counts)


def score_selections(j,x,idx,H,L,Y,p376):
    results={}
    rows,ranks={},{}
    si=t.arange(len(Y),device=x.device)
    for key,choice in idx.items():
        z=p376 if choice is None else x[si,choice]@H.T
        packs=[measure(a,L,b,True) for a,b in zip(z.split(384),Y.split(384))]
        rows[key],ranks[key]=[t.cat(v) for v in zip(*packs)]
        c=int(j)-1
        results[key]=rows[key][:,[c,c+2,4,5,11]].numpy()
        del z
    return results,replay(j,rows,ranks,L,Y)


def report(halves,y):
    metrics=[h[0] for h in halves]
    m={k:np.stack([d[k] for d in metrics]) for k in metrics[0]}
    H=np.stack([v[1] for v in halves])
    result={}
    for label,mask in [('all',np.ones_like(H[:,0])),('fp_dominated',H[:,0]),('common',H[:,1]),('different',H[:,2])]:
        used=mask.any(0)
        if not used.any():continue
        def avg(v):
            return (v*mask[:,:,None]).mean(0)
        def subset(v):
            return (v*mask[:,:,None]).sum(0)[used]/mask.sum(0)[used,None]
        g={k:subset(a) for k,a in m.items()}
        sub=y[used]
        delta={k:deltas(v-g['fp'],sub) for k,v in g.items() if k!='fp'}
        gain={k:interval(avg(v-m['fp'])[:,0],y) for k,v in m.items() if k!='fp'}
        r=dict(queries=int(used.sum()),folds=int(mask.sum()),classes=len(np.unique(sub)),
               metrics={k:v.mean(0).tolist() for k,v in g.items()},vs_fp=delta,points_all=gain,
               vs_random=interval(g['rival'][:,0]-g['random'][:,0],sub),
               vs_ap=interval(g['rival'][:,0]-g['ap'][:,0],sub),
               max_if_perfect=interval(((100-m['fp'][:,:,0])*mask).mean(0),y))
        result[label]=r
        print(label,r['queries'],r['folds'],[round(v[0],3) for v in r['metrics'].values()],gain['rival'],flush=True)
    return result


def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    prev=earlier(j,sha,'write_covariance')
    split=earlier(j,sha,'tail_specificity')
    T=T.double()
    s=reference(f,Q,None,h,B,T)
    check=shots(j,m,reference,s,T)
    # All 49 patch score lines are independent of the set of candidates.
    x=V.cuda()
    def patch_score(u,a,v,b,c,d):
        r=t.cat([u[:,None],v],1)@b.T
        return {str(k):v for k,v in enumerate(r.unbind(1))}
    ids=np.linspace(0,len(x)-1,8,dtype=int).tolist()
    sample=x[ids]@h.T
    # Use flat indexing for the selected rows while avoiding a full Qx49xG buffer.
    class Ref:
        def __init__(self,k):self.k=k
        def __getitem__(self,index):
            assert index==ids
            return sample[:,self.k]
    pixel=shots(j,m,patch_score,{str(k):Ref(k) for k in range(50)},T)
    check['patch_max_abs']=max(pixel['max_abs'].values())
    names,L,Y,pi=labels(j)
    rows,ranks,metrics,maps,_,_=grade(j,s)
    for k in metrics:assert abs(np.subtract(metrics[k],prev['metrics'][k])).max()<1.e-6
    _,files,gl,_,_=paths('sketchy_'+j)
    folds,info=partition(j,files,gl.numpy(),pi)
    assert info==split['partition']
    lab=gl.cuda()
    near=(x[:,1:]*x[:,:1]).sum(2).argmax(1)+1
    k=len(names)
    rnd=t.randint(0,k-1,(len(Y),),generator=t.Generator().manual_seed(42)).cuda()
    rnd+=rnd>=Y
    assert (rnd!=Y).all()
    test=[]
    for i,sub in enumerate(folds):
        L0=lab[sub]
        r,a,valid=opponent(s['fp'][:,sub],L0,Y)
        w,b,_=opponent(s['p376'][:,sub],L0,Y)
        same=a&b&(r==w)
        different=a&b&(r!=w)
        weights=t.stack([a,same,different]).cpu().numpy()
        print(j,i,'counts',weights.sum(1).tolist(),flush=True)
        auc=wins(x,h[sub],L0,Y,r,rnd)
        A,ck=audit(x,h[sub],L0,Y)
        print(j,i,'patch checks',ck,flush=True)
        # If no rival entered the FP top 200, explicitly retain FP.
        choice=auc[:,:,0].argmax(1)
        choice[~valid]=0
        rand=auc[:,:,1].argmax(1)
        rand[~valid]=0
        select=dict(fp=t.zeros_like(Y),p376=None,near=near,rival=choice,
                    random=rand,ap=A[:,:,int(j)-1].argmax(1))
        oth=folds[1-i]
        res,kd=score_selections(j,x,select,h[oth],lab[oth],Y,s['p376'][:,oth])
        test.append((res,weights,ck,kd))
    out=report(test,Y.cpu().numpy())
    record('shared_rival_limit',j,sha,check,metrics,rows,ranks,L,Y,start,diagnostic_only=out,partition=info,
           fold_kd=[{"sampled_patches":v[2],"selected":v[3]} for v in test],bootstrap_by_class=10000)


if __name__=='__main__':main(run)
